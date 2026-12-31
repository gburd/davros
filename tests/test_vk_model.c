/*
 * tests/test_vk_model.c — the Vulkan forward pass against the CPU one
 * (2026-11-11). Needs a Vulkan build (make VULKAN=1) and a model
 * (DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf); skipped otherwise. Any
 * Vulkan device works, llvmpipe included, so CI checks the shaders without a
 * GPU. DAVROS_VK_DEVICE=n picks a device.
 *
 * Checked, for single rows and batches mixing two slots and positions:
 *   - logits agree with transformer_forward / transformer_forward_multi_ex
 *     (relative L2 error and the same argmax);
 *   - greedy generation of 16 tokens gives the same token ids.
 * Parts 1-6 run the f32-activation kernels (DAVROS_VK_IDOT=0). Part 7 runs
 * Q8_0 decode on 8-bit activations (matvec_q8, forced on with
 * DAVROS_VK_IDOT=1 so llvmpipe runs it too) and bounds how far its next-token
 * distributions move from the CPU's f32-activation ones (KL divergence),
 * one row at a time and as one prompt step on matmul_q8.
 * The test links the Vulkan module's objects (make VULKAN=1) rather than
 * loading davros-vulkan.so, so it can drive vk_model directly.
 * Part 3 also checks the command-buffer cache (2026-11-15): decode steps
 * after the first replay a stored recording, and a replayed step gives the
 * bits of a freshly recorded one.
 * Parts 1-7 keep the device KV cache in F32 (DAVROS_VK_KV=f32) so they
 * compare kernels at the CPU's precision. Part 8 runs the default F16 KV
 * cache: 32 greedy tokens and every step's argmax as the CPU's, and every
 * logit within KV16_MAX_DIFF of the CPU's. Part 9 checks batch invariance
 * on the default decode path (8-bit activations, F16 KV, then 8-bit KV): a
 * row's logits in 16-row steps have the bits of its logits in 1-row steps.
 * Part 10
 * runs a step mixing prompt runs (attn_rows) with a lone row (attn). Part
 * 11 runs steps through the host's fence wait (DAVROS_VK_FENCE_WAITER=1). Part
 * 12: a decode row's logits keep their bits when draft rows join its step,
 * and (12b) when drafts take the step past one classifier pass.
 * Part 13 (2026-11-29): the 8-bit KV cache against the CPU's (--kv-type i8),
 * each scored against the F32 cache.
 * Part 14 (2026-12-02): YaRN RoPE against the CPU's, the model's Config
 * with YaRN switched on.
 * Part 16 (2026-12-06): GQA attention's bits at two part contexts.
 * First, without a device: the Q4_K x8 unpack against the loader's repack.
 * Long CPU references run after their GPU steps, not between them: on a
 * GPU whose driver powers it down when idle (nouveau's runtime PM, 5 s), a
 * gap of seconds makes the next steps slower or fail (2026-11-25).
 */
#include "test_harness.h"
#include "backend/backend.h"
#include "cli/model_load.h"
#include "core/run_state.h"
#include "kv_cache/sliding_window.h"
#include "speculative/spec_scratch.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/lora.h"
#include "transformer/steering.h"
#include "gpu/vk.h"
#include "gpu/vk_model.h"
#include "math/matmul_q4k_x8.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/forward.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/gemma4.h"
#include "transformer/gemma3n.h"
#include "transformer/moe_router.h"
#include "transformer/nemotron_h.h"
#include "transformer/qwen4.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(DAVROS_HAS_VULKAN)
/* Part 11's begin as DvBackendOps.begin, so dv_part_begin takes the step's
 * wait from the model as the engine's device thread does. */
static int waiter_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    return vk_model_forward_begin((VkModel *)(void *)p, s->tokens, s->pos, s->slot, s->want, s->n,
                                  fence_fd);
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

/* KL(p || q) in nats for the softmax distributions of logits p and q. */
static double kl_div(const float *p, const float *q, int n) {
    double mp = p[0], mq = q[0], zp = 0, zq = 0, s = 0;
    for (int i = 1; i < n; i++) { if (p[i] > mp) mp = p[i]; if (q[i] > mq) mq = q[i]; }
    for (int i = 0; i < n; i++) { zp += exp(p[i] - mp); zq += exp(q[i] - mq); }
    for (int i = 0; i < n; i++) {
        double lp = p[i] - mp - log(zp), lq = q[i] - mq - log(zq);
        s += exp(lp) * (lp - lq);
    }
    return s;
}

/* The f32 reference's top-1 minus top-2 logit at each of n rows of x ([n][V]) into margin[]. */
static void top2_margins(const float *x, int n, int V, double *margin) {
    for (int p = 0; p < n; p++) {
        const float *r = x + (size_t)p * V;
        float a = -INFINITY, b = -INFINITY;
        for (int i = 0; i < V; i++) {
            if (r[i] > a) { b = a; a = r[i]; }
            else if (r[i] > b) b = r[i];
        }
        margin[p] = (double)a - b;
    }
}

/* A position whose f32 reference puts its top two logits closer than this is a near tie for
 * kl_8bit_check, which judges a part with at most a quarter of its n positions near ties. */
#define KL_NEAR_TIE 0.05
#define KL_NEAR_TIE_MAX(n) ((n) / 4)

/* Parts 7 and 7b's comparison of the GPU's 8-bit path with the CPU's: the mean KL divergence
 * from f32 over the n positions, kc[] the CPU's and kg[] the GPU's, without the positions
 * skip[] marks (near ties, kl_8bit_check) and the one position whose KL (CPU's or GPU's) is
 * largest of the rest, as *cpu and *gpu; that position in *worst. One position can carry the
 * whole mean: where the next-token distribution is close to flat at its top, a few 8-bit
 * roundings move it far, and which side moves it further is chance. A bug in the 8-bit path
 * moves most positions, so it moves the mean of the rest too; the caller checks the dropped
 * position on its own, against a looser bound. */
static void kl_without_worst(const double *kc, const double *kg, const unsigned char *skip, int n,
                             double *cpu, double *gpu, int *worst) {
    int w = -1, m = 0;
    for (int p = 0; p < n; p++)
        if (!skip[p] && (w < 0 || fmax(kc[p], kg[p]) > fmax(kc[w], kg[w]))) w = p;
    double sc = 0, sg = 0;
    for (int p = 0; p < n; p++)
        if (p != w && !skip[p]) { sc += kc[p]; sg += kg[p]; m++; }
    *cpu = m ? sc / m : 0;
    *gpu = m ? sg / m : 0;
    *worst = w;
}

/* Parts 7 and 7b's checks of the GPU's per-position KL kg[] against the CPU 8-bit path's kc[]
 * (n positions; margin[]: the f32 reference's top-2 margin there, top2_margins): the mean
 * without the near ties and the worst other position within 2x the CPU's (kl_without_worst),
 * and that worst position on its own within 10x the CPU's there plus 1e-3, from the spread
 * measured on llvmpipe (Granite's worst 6.9x the CPU's, SmolLM2-135M's 2.3x, Qwen3-0.6B's
 * 1.0x). A near tie (margin under KL_NEAR_TIE, from the CPU's f32 reference only, so every
 * device judges the same positions) is held to max(5x the mean of the other positions, 0.1)
 * instead: there 8-bit rounding differences that are not bugs compound. On an A10G, Granite
 * 3.3 2B Q8_0's position 18 (margin 0.040) gives KL 2.9e-2 (one-row steps) and 3.3e-2 (a
 * 24-row step) against the CPU's 2.8e-3, while the other 23 positions match within 1.12x and
 * both paths quantize every attention input to the same codes; fed the same input, layer 9's
 * output there differs 1900x the median position's, from its wo matvec on identical codes. How
 * many near ties a part has is the fixture's own (mla-tiny 4 of 24, LFM2-1.2B Q8_0 3, Granite
 * 1), the same on every device; more than KL_NEAR_TIE_MAX of them fail the part, since the
 * mean would then judge under 17 of 24 positions. what names the part. */
static void kl_8bit_check(const char *what, const double *kc, const double *kg,
                          const double *margin, int n) {
    unsigned char tie[96] = { 0 };
    int nt = 0;
    for (int p = 0; p < n && p < 96; p++) nt += tie[p] = margin[p] < KL_NEAR_TIE;
    char msg[192];
    snprintf(msg, sizeof(msg), "%s: at most %d of %d positions near ties (f32 top-2 margin under "
             "%.2f) to judge", what, KL_NEAR_TIE_MAX(n), n, KL_NEAR_TIE);
    TEST_ASSERT(nt <= KL_NEAR_TIE_MAX(n), msg);
    double c = 0, g = 0;
    int w = 0;
    kl_without_worst(kc, kg, tie, n, &c, &g, &w);
    for (int p = 0; p < n; p++) {
        if (!tie[p]) continue;
        const double b = fmax(5 * g, 0.1);
        printf("  %s: position %d a near tie (margin %.3f): GPU KL %.2e, CPU %.2e, bound %.2e\n",
               what, p, margin[p], kg[p], kc[p], b);
        snprintf(msg, sizeof(msg), "%s: near-tie position %d's KL within max(5x the others' mean, "
                 "0.1)", what, p);
        TEST_ASSERT(kg[p] <= b, msg);
    }
    printf("  %s: without position %d (CPU %.2e, GPU %.2e), mean KL GPU %.2e, CPU %.2e\n", what,
           w, kc[w], kg[w], g, c);
    snprintf(msg, sizeof(msg), "%s: GPU within 2x the CPU 8-bit path's KL divergence (the mean "
             "without position %d)", what, w);
    TEST_ASSERT(g <= 2 * c + 1e-4, msg);
    snprintf(msg, sizeof(msg), "%s: position %d's KL within 10x the CPU's plus 1e-3", what, w);
    TEST_ASSERT(kg[w] <= 10 * kc[w] + 1e-3, msg);
}

/* Whether the model holds a 2-D weight in a type other than F32, F16 or
 * BF16, i.e. a projection or expert the 8-bit paths (matvec_q8, matmul_q8,
 * matvec_kq) can run. Without one, every matmul of a prompt step past
 * MV_ROWS_CM rows is the f16 cooperative-matrix matmul. */
static int has_8bit_weights(const LoadedModel *M) {
    const GGUFHeader *h = &M->gguf_hdr;
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        const GGUFTensor *t = &h->tensors[i];
        if (t->n_dims >= 2 && t->type != GGUF_TYPE_F32 && t->type != GGUF_TYPE_F16 &&
            t->type != GGUF_TYPE_BF16)
            return 1;
    }
    return 0;
}
/* Largest |a[i] - b[i]|, as a fraction of the range of b (the reference):
 * logits of larger models spread wider, and so do their rounding errors. */
static double max_diff(const float *a, const float *b, int n) {
    double m = 0, lo = b[0], hi = b[0];
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - b[i]);
        if (d > m) m = d;
        if (b[i] < lo) lo = b[i];
        if (b[i] > hi) hi = b[i];
    }
    return m / (hi > lo ? hi - lo : 1);
}

static double rel_l2(const float *a, const float *b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
    return sqrt(num / (den > 0 ? den : 1));
}

/* Sections skipped by room_for_part, which the summary counts apart from the passes. */
static int g_room_skips;

/* Whether the device has room for another part of the whole model beside the ones the
 * test holds (n_slots x max_seq, max_rows a step, the KV at its default kind), as
 * test_cu_model's room_for_copy asks: free device-local memory (vk_device_free_bytes)
 * at least the part's vk_model_fixed_bytes and KV. A device without VK_EXT_memory_budget
 * reports 0 free and is taken to have room, as before. DAVROS_VK_TEST_NO_ROOM=1 says there
 * is none (the skip's own check). Prints the skip with what does not fit. */
static int room_for_part(VkCtx *vk, LoadedModel *M, int n_slots, int max_seq, int max_rows,
                         const char *what) {
    const Config *c = &M->config;
    const size_t kv = vk_model_kv_bytes_per_pos(c, &M->moe_config, 0, c->n_layers, VK_KV_DEFAULT);
    const size_t need = vk_model_fixed_bytes(vk, c, &M->weights, &M->moe_config, 0, c->n_layers,
                                             n_slots, max_seq, max_rows, VK_ATTN_HEAD, NULL, 0) +
                        kv * (size_t)n_slots * (size_t)max_seq;
    const size_t fr = vk_device_free_bytes(vk);
    const char *no = getenv("DAVROS_VK_TEST_NO_ROOM");
    if (!(no && *no == '1') && (fr == 0 || fr >= need)) return 1;
    printf("  (%.2f GB free on the device, another part takes %.2f GB) %s skipped (room)\n",
           (double)fr / 1e9, (double)need / 1e9, what);
    g_room_skips++;
    return 0;
}

/* TEST_SUMMARY, after a line with the sections room_for_part skipped, if any. */
#define VK_SUMMARY() do { \
    if (g_room_skips > 0) \
        printf("\n=== %d passed, %d skipped (room) ===", tn_tests_passed, g_room_skips); \
    TEST_SUMMARY(); \
} while (0)

/* The CPU's reference weights (2026-11-19). For F32, F16 and Q8_0 models,
 * the model's own (the CPU runs Q8_0 on F32 activations here, as the GPU
 * does). The CPU's K-quant kernels round activations to 8 bits (Q8_K), which
 * moves SmolLM2-1.7B Q4_K_M's logits at its first position by 2.1 relative
 * L2 from the same weights in F32, against 2e-3 for the GPU: so for a model
 * with Q4_K or Q6_K projections the reference is a copy with those
 * projections dequantized to F32. A K-quant classifier becomes a BF16 table
 * on both sides (the GPU's copy of a BF16 head is exact in F16), so the
 * comparison measures the projections; test_vk_ops checks the K-quant
 * kernels themselves, the head's included. */
static TransformerWeights R;
static NemotronHWeights R_nemo;   /* LFM2: R's copy of the hybrid stack (lfm2_ref) */
static int built;
static tn_u16 *bf_head;   /* the K-quant head as BF16, shared with M's weights */
static int ref_q5k;       /* the device keeps Q5_K (vk_q5k_native): dequantize, not Q8_0 */

/* R's shared experts (Qwen2-MoE) as F32 copies, their types GGUF_TYPE_F32, from the
 * weights the GPU gets: the types the upload converts to Q8_0 (vk_q8_0_source_type) as
 * that Q8_0, dequantized. cpu_weights_free frees them. */
static void shared_to_f32(LoadedModel *M) {
    const TransformerWeights *w = &M->weights;
    const int L = M->config.n_layers, dim = M->config.dim;
    const int sh = M->moe_config.shared_expert_hidden_dim;
    tn_i8 ***fs[3] = { &R.moe_shared_w1, &R.moe_shared_w3, &R.moe_shared_w2 };
    int **ts[3] = { &R.shared_w1_type_per_layer, &R.shared_w3_type_per_layer,
                    &R.shared_w2_type_per_layer };
    tn_i8 **src[3] = { w->moe_shared_w1, w->moe_shared_w3, w->moe_shared_w2 };
    const int *st[3] = { w->shared_w1_type_per_layer, w->shared_w3_type_per_layer,
                         w->shared_w2_type_per_layer };
    const size_t e = (size_t)dim * sh;
    for (int i = 0; i < 3; i++) {
        *fs[i] = (tn_i8 **)calloc((size_t)L, sizeof(tn_i8 *));
        *ts[i] = (int *)calloc((size_t)L, sizeof(int));   /* GGUF_TYPE_F32 == 0 */
        const int n = i == 2 ? sh : dim, d = i == 2 ? dim : sh;
        for (int l = 0; l < L; l++) {
            if (!src[i][l]) continue;
            float *f = (float *)malloc(e * sizeof(float));
            const int t = st[i][l];
            const int conv = t == GGUF_TYPE_Q5_K && ref_q5k ? -1 : t;
            unsigned char *q = NULL;
            if (conv >= 0 && conv != GGUF_TYPE_F32 && conv != GGUF_TYPE_F16 &&
                conv != GGUF_TYPE_BF16 && conv != GGUF_TYPE_Q8_0 && conv != GGUF_TYPE_Q4_K &&
                conv != GGUF_TYPE_Q6_K) {
                q = (unsigned char *)malloc(e / 32 * 34);
                TEST_ASSERT(q && vk_to_q8_0(q, src[i][l], conv, n, d) == 0,
                            "convert a shared expert to Q8_0");
            }
            gguf_dequant(f, q ? (const void *)q : (const void *)src[i][l],
                         q ? GGUF_TYPE_Q8_0 : t, e);
            free(q);
            (*fs[i])[l] = (tn_i8 *)f;
        }
    }
}

/* The reference form of a projection set (layer l of [0, L): n[l] x d[l]):
 * a copy of the arrays with each type the upload converts to Q8_0 as that
 * Q8_0 (vk_to_q8_0, run on the CPU's F32-activation Q8_0 kernel: the same
 * weights both sides) and each K-quant dequantized to F32. A layer with no
 * matrix in the set (Qwen3.5 keeps its linear and full-attention layers'
 * projections apart) stays NULL. */
static void ref_matrices(tn_i8 ***fs, int **ts, int L, const int *n, const int *d) {
    tn_i8 **src = *fs;
    const int *st = *ts;
    *fs = (tn_i8 **)calloc((size_t)L, sizeof(tn_i8 *));
    *ts = (int *)calloc((size_t)L, sizeof(int));
    for (int l = 0; l < L; l++) {
        const size_t e = (size_t)n[l] * d[l];
        (*fs)[l] = src[l];
        (*ts)[l] = st[l];
        if (!src[l]) continue;
        const int conv = st[l] == WEIGHT_TYPE_Q5K && ref_q5k ? -1 : vk_q8_0_source_type(st[l]);
        if (conv >= 0) {
            unsigned char *q = (unsigned char *)malloc(e / 32 * 34);
            TEST_ASSERT(q && vk_to_q8_0(q, src[l], conv, n[l], d[l]) == 0, "convert to Q8_0");
            (*fs)[l] = (tn_i8 *)q;
            (*ts)[l] = WEIGHT_TYPE_Q8_0;
            continue;
        }
        if (st[l] != WEIGHT_TYPE_Q4K && st[l] != WEIGHT_TYPE_Q4K_X8 &&
            st[l] != WEIGHT_TYPE_Q5K && st[l] != WEIGHT_TYPE_Q6K)
            continue;
        float *f = (float *)malloc(e * sizeof(float));
        if (st[l] == WEIGHT_TYPE_Q6K) gguf_dequant_q6_k(f, src[l], e);
        else if (st[l] == WEIGHT_TYPE_Q5K) gguf_dequant_q5_k(f, src[l], e);
        else if (st[l] == WEIGHT_TYPE_Q4K) gguf_dequant_q4_k(f, src[l], e);
        else {
            unsigned char *q = (unsigned char *)malloc(e / 256 * 144);
            vk_q4k_unpack_x8(q, (const unsigned char *)src[l], n[l], d[l]);
            gguf_dequant_q4_k(f, q, e);
            free(q);
        }
        (*fs)[l] = (tn_i8 *)f;
        (*ts)[l] = WEIGHT_TYPE_F32;
    }
}

/* LFM2 (row 5-271): the CPU runs the hybrid stack (w->nemo), not R's per-layer arrays, so
 * R gets its own copy of the stack (R_nemo) reading R's reference forms: R's arrays (the
 * loader's views, lfm2_layer_views) for attention and the FFNs, and for the short
 * convolutions' in_proj and out_proj, which have no view, reference forms of their own. */
static void lfm2_ref(const TransformerWeights *w, int dim) {
    const NemotronHWeights *nw = w->nemo;
    const int L = nw->n_layers;
    R_nemo = *nw;
    R_nemo.layers = (NemoLayer *)malloc((size_t)L * sizeof(NemoLayer));
    tn_i8 **mat[2] = { (tn_i8 **)calloc((size_t)L, sizeof(tn_i8 *)),
                       (tn_i8 **)calloc((size_t)L, sizeof(tn_i8 *)) };
    int *ty[2] = { (int *)calloc((size_t)L, sizeof(int)), (int *)calloc((size_t)L, sizeof(int)) };
    int *ns = (int *)calloc((size_t)L, sizeof(int)), *ds = (int *)calloc((size_t)L, sizeof(int));
    TEST_ASSERT(R_nemo.layers && mat[0] && mat[1] && ty[0] && ty[1] && ns && ds,
                "the LFM2 reference stack");
    if (!R_nemo.layers || !mat[0] || !mat[1] || !ty[0] || !ty[1] || !ns || !ds) return;
    memcpy(R_nemo.layers, nw->layers, (size_t)L * sizeof(NemoLayer));
    for (int l = 0; l < L; l++) {
        const NemoShortConv *C = &nw->layers[l].conv;
        if (nw->layers[l].kind != NEMO_SHORTCONV) continue;
        mat[0][l] = (tn_i8 *)C->in_proj; ty[0][l] = C->in_type;
        mat[1][l] = (tn_i8 *)C->out_proj; ty[1][l] = C->out_type;
    }
    for (int k = 0; k < 2; k++) {
        tn_i8 **m0 = mat[k];
        int *t0 = ty[k];
        for (int l = 0; l < L; l++) { ns[l] = dim; ds[l] = k ? dim : 3 * dim; }
        ref_matrices(&mat[k], &ty[k], L, ns, ds);   /* new arrays out, the old ones ours */
        free(m0);
        free(t0);
    }
    for (int l = 0; l < L; l++) {
        NemoLayer *Y = &R_nemo.layers[l];
        if (Y->kind == NEMO_SHORTCONV) {
            Y->conv.in_proj = (const uint8_t *)mat[0][l], Y->conv.in_type = ty[0][l];
            Y->conv.out_proj = (const uint8_t *)mat[1][l], Y->conv.out_type = ty[1][l];
        } else {
            Y->attn.wq = (const uint8_t *)R.wq[l], Y->attn.wq_type = R.wq_type[l];
            Y->attn.wk = (const uint8_t *)R.wk[l], Y->attn.wk_type = R.wk_type[l];
            Y->attn.wv = (const uint8_t *)R.wv[l], Y->attn.wv_type = R.wv_type[l];
            Y->attn.wo = (const uint8_t *)R.wo[l], Y->attn.wo_type = R.wo_type[l];
        }
        Y->ffn.gate = (const uint8_t *)R.w1[l], Y->ffn.gate_type = R.w1_type[l];
        Y->ffn.up = (const uint8_t *)R.w3[l], Y->ffn.up_type = R.w3_type[l];
        Y->ffn.down = (const uint8_t *)R.w2[l], Y->ffn.down_type = R.w2_type[l];
    }
    free(mat[0]); free(mat[1]); free(ty[0]); free(ty[1]); free(ns); free(ds);
    R.nemo = &R_nemo;
}

static const TransformerWeights *cpu_weights(LoadedModel *M) {
    TransformerWeights *w = &M->weights;
    if (built) return built > 0 ? &R : w;
    built = -1;
    const Config *c = &M->config;
    int L = c->n_layers, dim = c->dim, hid = c->hidden_dim;
    const MoEConfig *mc = &M->moe_config;
    /* A Qwen3 or Qwen3.5 with its own head width (vk_model.c's head_width()). */
    const int q35 = mc->has_linear_attn;
    int hd = (mc->has_qk_norm || q35) && mc->attn_head_dim > 0 ? mc->attn_head_dim
                                                               : dim / c->n_heads;
    int moe = mc->is_moe && w->has_expert_quant && w->expert_w13_quant_per_layer;
    /* Gemma 4 26B-A4B: a dense branch beside the experts, its projections in w1 .. w3. */
    const int g4m = moe && w->g4 && w->g4->router_scale;
    int kq = 0;
    for (int l = 0; moe && l < L; l++) {
        int a = w->expert_w13_quant_per_layer[l], b = w->expert_w2_quant_per_layer[l];
        /* Q5_0, Q5_1 and Q8_0 too: the CPU's executor dots them on 8-bit activations, the
         * GPU's moe_mm on f32 ones. */
        kq |= a == GGUF_TYPE_Q4_K || a == GGUF_TYPE_Q6_K || b == GGUF_TYPE_Q4_K ||
              b == GGUF_TYPE_Q6_K || a == GGUF_TYPE_Q5_0 || a == GGUF_TYPE_Q5_1 ||
              b == GGUF_TYPE_Q5_0 || b == GGUF_TYPE_Q5_1 || a == GGUF_TYPE_Q8_0 ||
              b == GGUF_TYPE_Q8_0 || a == GGUF_TYPE_Q5_K || b == GGUF_TYPE_Q5_K;
    }
    /* A shared expert (Qwen2-MoE) in any type but F32: the CPU's fused executor rounds
     * its activations to 8 bits, the GPU's f32 kernels do not. */
    const int shared = moe && mc->n_shared_experts > 0 && w->moe_shared_w1 &&
                       w->shared_w1_type_per_layer && w->shared_w2_type_per_layer &&
                       w->shared_w3_type_per_layer;
    for (int l = 0; shared && l < L; l++)
        kq |= w->moe_shared_w1[l] && (w->shared_w1_type_per_layer[l] != GGUF_TYPE_F32 ||
                                      w->shared_w3_type_per_layer[l] != GGUF_TYPE_F32 ||
                                      w->shared_w2_type_per_layer[l] != GGUF_TYPE_F32);
    for (int l = 0; l < L; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l], w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        for (int i = 0; i < (moe && !g4m ? 4 : 7); i++)
            kq |= t[i] == WEIGHT_TYPE_Q4K || t[i] == WEIGHT_TYPE_Q4K_X8 ||
                  t[i] == WEIGHT_TYPE_Q5K || t[i] == WEIGHT_TYPE_Q6K ||
                  vk_q8_0_source_type(t[i]) >= 0;
        for (int k = 0; q35 && k < 5; k++) {
            const int tk = w->q35_ssm_type[k][l];
            kq |= tk == WEIGHT_TYPE_Q4K || tk == WEIGHT_TYPE_Q5K || tk == WEIGHT_TYPE_Q6K ||
                  vk_q8_0_source_type(tk) >= 0;
        }
        for (int k = 0; c->ple_dim > 0 && w->g4 && k < 2; k++) {   /* Gemma 4's PLE tail */
            const int tk = k ? w->g4->proj_type[l] : w->g4->gate_type[l];
            kq |= tk == WEIGHT_TYPE_Q4K || tk == WEIGHT_TYPE_Q4K_X8 || tk == WEIGHT_TYPE_Q5K ||
                  tk == WEIGHT_TYPE_Q6K || vk_q8_0_source_type(tk) >= 0;
        }
        for (int k = 0; mc->sconv_layers && moe_layer_is_sconv(mc, l) && k < 2; k++) {
            const NemoShortConv *C = &w->nemo->layers[l].conv;
            const int tk = k ? C->out_type : C->in_type;
            kq |= tk == WEIGHT_TYPE_Q4K || tk == WEIGHT_TYPE_Q5K || tk == WEIGHT_TYPE_Q6K ||
                  vk_q8_0_source_type(tk) >= 0;
        }
    }
    if (!kq) return w;
    R = *w;
    tn_i8 ***fs[7] = { &R.wq, &R.wk, &R.wv, &R.wo, &R.w1, &R.w2, &R.w3 };
    int **ts[7] = { &R.wq_type, &R.wk_type, &R.wv_type, &R.wo_type, &R.w1_type, &R.w2_type, &R.w3_type };
    if (moe) {
        /* Routed experts: dequantized to F32, so the CPU's expert path takes F32 activations
         * as the GPU's moe_mm does. Q8_0 experts stay as they are: under
         * tn_q8_0_f32_activations the executor dequantizes and dots them as F32 copies, with
         * the copies' bits (moe_experts.c's q8_0_f32_rows), and the copies of all of them
         * would not fit (GigaChat3.1-10B Q8_0: 37.7 GB on a 16 GB host). */
        int ne = mc->num_experts, eh = mc->expert_hidden_dim;
        tn_i8 ****es[3] = { &R.moe_w1, &R.moe_w3, &R.moe_w2 };
        int **et[2] = { &R.expert_w13_quant_per_layer, &R.expert_w2_quant_per_layer };
        int *src_t[2] = { w->expert_w13_quant_per_layer, w->expert_w2_quant_per_layer };
        for (int i = 0; i < 2; i++) {
            *et[i] = (int *)calloc((size_t)L, sizeof(int));   /* GGUF_TYPE_F32 == 0 */
            for (int l = 0; l < L; l++)
                if (src_t[i][l] == GGUF_TYPE_Q8_0) (*et[i])[l] = GGUF_TYPE_Q8_0;
        }
        for (int i = 0; i < 3; i++) {
            tn_i8 ***src = *es[i];
            *es[i] = (tn_i8 ***)calloc((size_t)L, sizeof(tn_i8 **));
            for (int l = 0; l < L; l++) {
                /* DeepSeek's leading dense layers have no experts. */
                if (!src[l] || !moe_layer_is_moe(mc, l)) continue;
                (*es[i])[l] = (tn_i8 **)calloc((size_t)ne, sizeof(tn_i8 *));
                int t = src_t[i == 2][l];
                size_t e = (size_t)dim * eh;
                for (int x = 0; x < ne; x++) {
                    if (t == GGUF_TYPE_Q8_0) continue;   /* cpu_weights_free: NULL, the file's */
                    float *f = (float *)malloc(e * sizeof(float));
                    gguf_dequant(f, src[l][x], t, e);
                    (*es[i])[l][x] = (tn_i8 *)f;
                }
                if (t == GGUF_TYPE_Q8_0) memcpy((*es[i])[l], src[l], (size_t)ne * sizeof(tn_i8 *));
            }
        }
        R.expert_w13_quant_type = R.expert_w2_quant_type = GGUF_TYPE_F32;
    }
    if (shared) shared_to_f32(M);
    for (int i = 0; i < (moe && !g4m ? 4 : 7); i++) {
        /* Gemma 4: each layer's own head width and KV heads (vk_model.c's layer_hd);
         * Qwen3.5's wq gives [Q | gate], twice the query width. */
        int *ns = (int *)calloc((size_t)L, sizeof(int));
        int *ds = (int *)calloc((size_t)L, sizeof(int));
        for (int l = 0; l < L; l++) {
            const int lhd = config_layer_head_dim(c, hd, mc->attn_head_dim_swa, l);
            const int lq = lhd * c->n_heads, lkv = lhd * config_layer_kv_heads(c, l);
            const int lh = w->ffn_dim ? w->ffn_dim[l] : hid;   /* Gemma 4 E2B's differ */
            /* MLA's wo reads every head's v_head_dim outputs (mla_attention.c). */
            const int wo_n = mc->has_mla ? c->n_heads * mc->v_head_dim : lq;
            const int n7[7] = { dim, dim, dim, wo_n, dim, lh, dim };
            const int d7[7] = { q35 ? 2 * lq : lq, lkv, lkv, dim, lh, dim, lh };
            ns[l] = n7[i];
            ds[l] = d7[i];
        }
        ref_matrices(fs[i], ts[i], L, ns, ds);
        free(ns);
        free(ds);
    }
    if (c->ple_dim > 0 && w->g4) {
        /* Gemma 4's per-layer embeddings: the tail's inp_gate and proj, and the model-wide
         * projection, in the GPU's forms, in R's copy of the Gemma 4 tables. */
        static Gemma4Weights g4r;
        g4r = *w->g4;
        int *ns = (int *)calloc((size_t)L, sizeof(int));
        int *ds = (int *)calloc((size_t)L, sizeof(int));
        tn_i8 **mp = g4r.model_proj;
        int *mpt = g4r.model_proj_type;
        const int pw = L * c->ple_dim;
        ref_matrices(&mp, &mpt, 1, &dim, &pw);
        g4r.model_proj[0] = mp[0];
        g4r.model_proj_type[0] = mpt[0];
        free(mp);
        free(mpt);
        for (int l = 0; l < L; l++) { ns[l] = dim; ds[l] = c->ple_dim; }
        ref_matrices(&g4r.gate, &g4r.gate_type, L, ns, ds);
        for (int l = 0; l < L; l++) { ns[l] = c->ple_dim; ds[l] = dim; }
        ref_matrices(&g4r.proj, &g4r.proj_type, L, ns, ds);
        free(ns);
        free(ds);
        R.g4 = &g4r;
    }
    if (q35) {
        /* The Gated DeltaNet layers' projections (vk_model.c's upload_linear); the
         * full-attention layers' are the 7 above, and each set skips the other's layers. */
        const int ss = mc->ssm_state_size, vd = mc->ssm_inner_size, nv = mc->ssm_time_step_rank;
        const int conv = 2 * mc->ssm_group_count * ss + vd;
        tn_i8 ***qs[5] = { &R.q35_ssm_qkv, &R.q35_ssm_gate, &R.q35_ssm_alpha, &R.q35_ssm_beta,
                           &R.q35_ssm_out };
        const int qn[5] = { dim, dim, dim, dim, vd }, qd5[5] = { conv, vd, nv, nv, dim };
        int *ns = (int *)calloc((size_t)L, sizeof(int));
        int *ds = (int *)calloc((size_t)L, sizeof(int));
        for (int k = 0; k < 5; k++) {
            for (int l = 0; l < L; l++) { ns[l] = qn[k]; ds[l] = qd5[k]; }
            ref_matrices(qs[k], &R.q35_ssm_type[k], L, ns, ds);
        }
        free(ns);
        free(ds);
    }
    if (w->wcls_raw && (w->wcls_raw_type == GGUF_TYPE_Q4_K || w->wcls_raw_type == GGUF_TYPE_Q6_K)) {
        size_t e = (size_t)c->vocab_size * dim;
        float *f = (float *)malloc(e * sizeof(float));
        if (w->wcls_raw_type == GGUF_TYPE_Q6_K) gguf_dequant_q6_k(f, w->wcls_raw, e);
        else gguf_dequant_q4_k(f, w->wcls_raw, e);
        tn_u16 *bf = (tn_u16 *)malloc(e * sizeof(tn_u16));
        for (size_t i = 0; i < e; i++) {
            uint32_t u;
            memcpy(&u, &f[i], 4);
            bf[i] = (tn_u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);   /* round to nearest even */
        }
        free(f);
        bf_head = bf;
        w->wcls_raw = NULL;     /* the GPU's head: the same table */
        w->wcls = bf;
        R.wcls_raw = NULL;
        R.wcls = bf;
    }
    if (mc->sconv_layers) lfm2_ref(w, dim);
    built = 1;
    printf("  (K-quant projections: the CPU reference runs them dequantized to F32, and the\n"
           "   types the upload converts to Q8_0 as that Q8_0)\n");
    return &R;
}

/* Frees lfm2_ref's copies: the short convolutions' reference forms (R's arrays, which
 * the rest of R_nemo reads, cpu_weights_free frees). */
static void lfm2_ref_free(const TransformerWeights *w) {
    for (int l = 0; R_nemo.layers && l < R_nemo.n_layers; l++) {
        const NemoShortConv *C = &R_nemo.layers[l].conv, *O = &w->nemo->layers[l].conv;
        if (C->in_proj != O->in_proj) free((void *)C->in_proj);
        if (C->out_proj != O->out_proj) free((void *)C->out_proj);
    }
    free(R_nemo.layers);
    memset(&R_nemo, 0, sizeof(R_nemo));
}

/* Frees cpu_weights' copies (before loaded_model_free; M's wcls goes back
 * to NULL, as the loader left it with a raw head). */
static void cpu_weights_free(LoadedModel *M) {
    if (built > 0) {
        TransformerWeights *w = &M->weights;
        tn_i8 **fs[7] = { R.wq, R.wk, R.wv, R.wo, R.w1, R.w2, R.w3 };
        tn_i8 **orig[7] = { w->wq, w->wk, w->wv, w->wo, w->w1, w->w2, w->w3 };
        int *ts[7] = { R.wq_type, R.wk_type, R.wv_type, R.wo_type, R.w1_type, R.w2_type, R.w3_type };
        const MoEConfig *mc = &M->moe_config;
        if (mc->is_moe) {
            tn_i8 ***es[3] = { R.moe_w1, R.moe_w3, R.moe_w2 };
            const int *et[3] = { R.expert_w13_quant_per_layer, R.expert_w13_quant_per_layer,
                                 R.expert_w2_quant_per_layer };
            for (int i = 0; i < 3; i++) {
                for (int l = 0; l < M->config.n_layers; l++) {
                    /* A Q8_0 layer's entries are the file's (cpu_weights kept them). */
                    for (int x = 0; es[i][l] && et[i][l] != GGUF_TYPE_Q8_0 &&
                                    x < mc->num_experts; x++)
                        free(es[i][l][x]);
                    free(es[i][l]);
                }
                free(es[i]);
            }
            free(R.expert_w13_quant_per_layer);
            free(R.expert_w2_quant_per_layer);
            tn_i8 **sf[3] = { R.moe_shared_w1, R.moe_shared_w3, R.moe_shared_w2 };
            int *stt[3] = { R.shared_w1_type_per_layer, R.shared_w3_type_per_layer,
                            R.shared_w2_type_per_layer };
            for (int i = 0; R.moe_shared_w1 != w->moe_shared_w1 && i < 3; i++) {
                for (int l = 0; l < M->config.n_layers; l++) free(sf[i][l]);
                free(sf[i]);
                free(stt[i]);
            }
        }
        const int g4m = w->g4 && w->g4->router_scale;   /* the dense branch beside the experts */
        for (int i = 0; i < (mc->is_moe && !g4m ? 4 : 7); i++) {
            for (int l = 0; l < M->config.n_layers; l++)
                if (fs[i][l] != orig[i][l]) free(fs[i][l]);
            free(fs[i]);
            free(ts[i]);
        }
        tn_i8 **qf[5] = { R.q35_ssm_qkv, R.q35_ssm_gate, R.q35_ssm_alpha, R.q35_ssm_beta,
                          R.q35_ssm_out };
        tn_i8 **qo[5] = { w->q35_ssm_qkv, w->q35_ssm_gate, w->q35_ssm_alpha, w->q35_ssm_beta,
                          w->q35_ssm_out };
        for (int k = 0; mc->has_linear_attn && k < 5; k++) {
            for (int l = 0; l < M->config.n_layers; l++)
                if (qf[k][l] != qo[k][l]) free(qf[k][l]);
            free(qf[k]);
            free(R.q35_ssm_type[k]);
        }
        if (R.g4 && R.g4 != w->g4) {   /* Gemma 4's per-layer embedding copies */
            const Gemma4Weights *g = w->g4, *r = R.g4;
            for (int l = 0; l < M->config.n_layers; l++) {
                if (r->gate[l] != g->gate[l]) free(r->gate[l]);
                if (r->proj[l] != g->proj[l]) free(r->proj[l]);
            }
            if (r->model_proj[0] != g->model_proj[0]) free(r->model_proj[0]);
            free(r->gate); free(r->gate_type); free(r->proj); free(r->proj_type);
        }
        if (bf_head && w->wcls == bf_head) w->wcls = NULL;
        free(bf_head);
        if (R.nemo == &R_nemo) lfm2_ref_free(w);
    }
    built = 0;
}

/* Bound on max |GPU - CPU| over a step's logits, as a fraction of the
 * CPU's logit range, with the F16 KV cache (parts 8 and 9). Part 8's CPU
 * reference rounds its own cache to F16 the same way, so the bound covers
 * accumulation order, not F16 rounding. Measured 2026-11-15 (RTX 3070 Ti,
 * Iris Xe, llvmpipe): 3.5e-4 SmolLM2-135M, 4.9e-4 SmolLM2-1.7B, 9.5e-4
 * Qwen2.5-1.5B. Planted bugs, lowest of the three models: K or V kept to 8
 * mantissa bits in kv_store 4.1e-3 / 3.6e-3, groups of four swapped on
 * load 0.83. */
#define KV16_MAX_DIFF 2e-3

/* The CPU's logits of its argmax a and the GPU's pick b differ by less
 * than KV16_MAX_DIFF of the logit range: a tie the bound allows either way
 * (test_cu_model's near_tie()). */
static int near_tie(const float *cl, int V, int a, int b) {
    float lo = cl[0], hi = cl[0];
    for (int i = 1; i < V; i++) { if (cl[i] < lo) lo = cl[i]; if (cl[i] > hi) hi = cl[i]; }
    return (double)cl[a] - cl[b] <= KV16_MAX_DIFF * (hi > lo ? hi - lo : 1);
}

/* f to the nearest F16 value (ties to even), as a float. */
static float round_f16(float f) {
    int e;
    if (f == 0.0f || !isfinite(f)) return f;
    (void)frexpf(f, &e);                 /* |f| = m 2^e, m in [0.5, 1) */
    if (e < -13) e = -13;                /* subnormal F16: quantum 2^-24 */
    float r = ldexpf(nearbyintf(ldexpf(f, 11 - e)), e - 11);
    return fabsf(r) > 65504.0f ? copysignf(INFINITY, f) : r;
}

/* Rounds the CPU's KV cache entries of position pos (every layer and KV
 * head) to F16, as kv_store.comp stores them on the device. */
static void cpu_kv_to_f16(RunState *s, const Config *cfg, int pos) {
    int hd = cfg->dim / cfg->n_heads;
    for (int l = 0; l < cfg->n_layers; l++)
        for (int h = 0; h < cfg->n_kv_heads; h++) {
            size_t o = KV_CACHE_IDX(l, h, pos, 0, cfg->n_kv_heads, s->max_seq_len, hd);
            for (int d = 0; d < hd; d++) {
                s->key_cache[o + d] = round_f16(s->key_cache[o + d]);
                s->value_cache[o + d] = round_f16(s->value_cache[o + d]);
            }
        }
}

/* Part 8: the default F16 KV cache with f32 activations against the CPU,
 * on attention kernel kind. After each step the CPU rounds the position it
 * just stored to F16 (the step itself used the unrounded values, so the
 * newest position differs by its rounding). The 8 prompt tokens, then 32
 * greedy tokens, one row per step: same argmax at every step, same token
 * ids, and every logit within KV16_MAX_DIFF of the CPU's, except at a step
 * where the CPU's router had a near tie (a layer's top-k choice within
 * KV16_MAX_DIFF of the scores' range, route_margin()): there an f32 step
 * that rounds otherwise may take the other expert, which moves that step's
 * logits by its output, with no fault in either (row 1-69: the q2m Q5_1
 * tiny's position 36, a margin of 1.1e-4, 2.7e-2 of the logit range). At
 * least 30 of the 40 steps must be clear of a tie. */
static void part8_run(VkModel *g, LoadedModel *M, ThreadPool *tp, const int *toks, int kind) {
    int V = M->config.vocab_size;
    float *gl = (float *)malloc((size_t)V * sizeof(float));
    const int L = M->config.n_layers, moe = M->moe_config.is_moe;
    int *ids = (int *)calloc((size_t)L * MOE_MAX_EXPERTS, sizeof(int));
    float *margin = (float *)malloc((size_t)L * sizeof(float));
    MoERouteFix rf = { .mode = MOE_ROUTE_RECORD, .top_k = M->moe_config.num_experts_per_tok,
                       .ids = ids, .rows_total = 1, .n_slots = L, .margin = margin };
    double worst = 0;
    int same_top = 1, same_tok = 1, gt = 0, ties = 0;
    M->state->current_pos = 0;
    for (int p = 0; gl && ids && margin && p < 40; p++) {
        int t = p < 8 ? toks[p] : gt, slot = 0;
        unsigned char want = 1;
        TEST_ASSERT(vk_model_forward(g, &t, &p, &slot, &want, 1, gl) == 0, "gpu step (F16 KV)");
        for (int l = 0; l < L; l++) margin[l] = 1.0f;
        if (moe) moe_route_fix_set(&rf);
        const float *cl = transformer_forward(t, p, &M->config, cpu_weights(M), M->state, &M->moe_config, tp);
        moe_route_fix_set(NULL);
        cpu_kv_to_f16(M->state, &M->config, p);
        float tie = 1.0f;
        for (int l = 0; l < L; l++) tie = fminf(tie, margin[l]);
        double e = max_diff(gl, cl, V);
        if (tie < KV16_MAX_DIFF) ties++;
        else if (e > worst) worst = e;
        gt = argmax(gl, V);
        if (gt != argmax(cl, V)) { same_top = 0; if (p >= 8) same_tok = 0; }
    }
    printf("  F16 KV cache, %s attention, 8 + 32 greedy steps: max |logit diff| %.2e of the "
           "logit range (bound %.0e; %d step%s at a router near tie not counted), argmax %s\n",
           kind == VK_ATTN_GQA ? "GQA-grouped" : "per-head", worst, KV16_MAX_DIFF, ties,
           ties == 1 ? "" : "s", same_top ? "same at every step" : "differs");
    TEST_ASSERT(same_top, "F16 KV: argmax matches the CPU at every step");
    TEST_ASSERT(same_tok, "F16 KV: 32 greedy tokens match the CPU");
    TEST_ASSERT(worst <= KV16_MAX_DIFF, "F16 KV: every logit within KV16_MAX_DIFF of the CPU");
    TEST_ASSERT(ties <= 10, "F16 KV: at least 30 of the 40 steps clear of a router near tie");
    free(gl);
    free(ids);
    free(margin);
}

/* Part 14 (2026-12-02): YaRN RoPE (rope.comp) against the CPU's
 * (rope.c), on the loaded model with YaRN switched on in a copy of its
 * Config: a factor of 4 and an original context of 128, so the ramp's
 * bounds fall inside the head and every pair takes one of its three
 * branches, at 40 positions one row at a time (positions past 128 are not
 * needed: the blend applies at every position). The CPU reads the same
 * Config. Same bound and argmax check as part 1. */
static void part14_yarn(VkCtx *vk, LoadedModel *M, ThreadPool *tp, const int *toks) {
    char err[256] = "";
    Config saved = M->config;
    M->config.rope_yarn_ext_factor = 1.0f;
    M->config.rope_freq_scale = 0.25f;
    M->config.rope_orig_ctx_len = 128;
    M->config.rope_yarn_attn_factor = 1.0f;
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 1, 64, 1, err,
                                 sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model with YaRN RoPE");
    int V = M->config.vocab_size;
    float *gl = (float *)malloc((size_t)V * sizeof(float));
    double worst = 0;
    int same_top = 1;
    M->state->current_pos = 0;
    for (int p = 0; g && gl && p < 40; p++) {
        int t = toks[p % 8], slot = 0;
        unsigned char want = 1;
        TEST_ASSERT(vk_model_forward(g, &t, &p, &slot, &want, 1, gl) == 0, "gpu step (YaRN)");
        const float *cl = transformer_forward(t, p, &M->config, cpu_weights(M), M->state,
                                              &M->moe_config, tp);
        double e = rel_l2(gl, cl, V);
        if (e > worst) worst = e;
        if (argmax(gl, V) != argmax(cl, V)) same_top = 0;
    }
    printf("  YaRN RoPE (factor 4, original context 128), 40 one-row steps: worst relative L2 "
           "%.2e, argmax %s\n", worst, same_top ? "same" : "differs");
    TEST_ASSERT(worst < 1e-3, "YaRN: single-row logits match the CPU (relative L2 < 1e-3)");
    TEST_ASSERT(same_top, "YaRN: argmax matches the CPU at every position");
    free(gl);
    vk_model_free(g);
    M->config = saved;
}

/* Part 17 (row 5-09, 2026-12-09): a sliding window of 20 on every other layer (from layer 0,
 * GPT-OSS's pattern), an output bias on every layer and, where the CPU reference is the
 * wide-head attention (qwen3moe_attention.c, the one that reads them), a sink logit per head,
 * planted into the test model. Slot 0 takes a 24-row prompt step (attn_rows) and 16 one-row
 * steps (attn), slot 1 the same 40 tokens one row a step on the GQA kernel; every wanted row's
 * logits against the CPU fed the same tokens one at a time. The steps keep to the matvec, as
 * part 20's do: past 4 rows cooperative matrices take f16 inputs, and on TinyMixtral with the
 * planted bias that flips the CPU router's pick at position 11 (a top-k margin of 1.1e-5 of
 * the scores' range, the others 2.4e-3 and up), whose KV every later row reads (an A10G: 1.04
 * at position 31, 3.1e-6 on the matvec; row 1-71). */
static void part17_window_sinks(VkCtx *vk, LoadedModel *M, ThreadPool *tp, const int *toks) {
    enum { P = 40, PR = 24, WIN = 20 };
    const Config saved = M->config;
    TransformerWeights *ws[2] = { &M->weights, built > 0 ? &R : NULL };
    const int L = M->config.n_layers, dim = M->config.dim, nh = M->config.n_heads;
    const int sinks = M->moe_config.has_qk_norm;
    if (M->moe_config.has_linear_attn || M->moe_config.has_mla || M->moe_config.sconv_layers) {
        printf("  (Qwen3.5's, MLA's and LFM2's attention take no output bias, sinks or window on "
               "the CPU) sliding window, sinks and output bias skipped\n");
        return;
    }
    float *bias = (float *)malloc((size_t)dim * sizeof(float));
    float *sk = (float *)malloc((size_t)nh * sizeof(float));
    float **bo = (float **)calloc((size_t)L, sizeof(float *));
    float **as = (float **)calloc((size_t)L, sizeof(float *));
    const int V = M->config.vocab_size;
    float *gl = (float *)malloc((size_t)P * V * sizeof(float));
    float *cl = (float *)malloc((size_t)P * V * sizeof(float));
    if (!bias || !sk || !bo || !as || !gl || !cl) {
        free(bias); free(sk); free(bo); free(as); free(gl); free(cl);
        TEST_ASSERT(0, "part 17's buffers");
        return;
    }
    /* At most 0.025 a layer: Qwen3's 28 layers summed 0.1 a layer into a residual far from
     * its trained range, where the prompt step's f16 activations alone moved the logits past
     * the bound (T4, 2026-12-09); a GPU that drops the bias still fails. */
    for (int i = 0; i < dim; i++) bias[i] = 0.005f * (float)((i * 37) % 11 - 5);
    /* Sinks of -1 to 3 in units of a score at the usual 1 / sqrt(head width) query scale, so
     * a model with a smaller one gets sinks as much smaller (at most as large: Gemma 4's scale
     * of 1 follows its QK norm). At -1 to 3 Granite 3.3's scale of 1/64, an eighth of the
     * usual, lets the sink outweigh the whole first row's scores, and that row's residual
     * leaves the range the model was trained on (a 24-row step's relative L2 5e-2 on CUDA
     * with every GEMM in f32; A10G, 2026-12-22). */
    const int hd17 = M->moe_config.has_qk_norm && M->moe_config.attn_head_dim > 0
                         ? M->moe_config.attn_head_dim : dim / nh;
    const float as17 = M->config.attn_scale > 0.0f ? M->config.attn_scale * sqrtf((float)hd17)
                                                   : 1.0f;
    for (int h = 0; h < nh; h++) sk[h] = (as17 < 1.0f ? as17 : 1.0f) * ((float)(h % 5) - 1.0f);
    for (int l = 0; l < L; l++) { bo[l] = bias; as[l] = sk; }
    M->config.swa_window = WIN;
    /* Gemma 4's pattern sets each layer's head width and KV heads (config_layer_head_dim,
     * config_layer_kv_heads): another one would not fit its weights, so it keeps its own. */
    if (M->moe_config.attn_head_dim_swa <= 0 && M->config.kv_heads_global <= 0)
        M->config.swa_pattern = 2;
    /* The loader's (calloc'd, freed with the weights). */
    float **keep_bo[2] = { NULL, NULL }, **keep_as[2] = { NULL, NULL };
    for (int i = 0; i < 2; i++) {
        if (!ws[i]) continue;
        keep_bo[i] = ws[i]->bo; keep_as[i] = ws[i]->attn_sinks;
        ws[i]->bo = bo;
        if (sinks) ws[i]->attn_sinks = as;
    }
    char err[256] = "";
    const char *old_mv = getenv("DAVROS_VK_MV_ROWS");
    char keep_mv[32] = "";
    if (old_mv) snprintf(keep_mv, sizeof(keep_mv), "%s", old_mv);
    setenv("DAVROS_VK_MV_ROWS", "24", 1);
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 2, 64, PR, err,
                                 sizeof(err));
    setenv("DAVROS_VK_MV_ROWS", old_mv ? keep_mv : "4", 1);   /* as part 20 restores it */
    TEST_ASSERT(g != NULL, "upload the model with a sliding window, sinks and an output bias");
    int seq[P], ps[P], sl[P];
    unsigned char wt[P];
    for (int p = 0; p < P; p++) { seq[p] = p < 8 ? toks[p] : 100 + (7 * p) % 500; ps[p] = p; }
    int ok = g != NULL;
    for (int p = 0; p < PR; p++) { sl[p] = 0; wt[p] = 1; }
    ok = ok && vk_model_forward(g, seq, ps, sl, wt, PR, gl) == 0;
    for (int p = PR; ok && p < P; p++) {
        int slot = 0;
        unsigned char w1 = 1;
        ok = vk_model_forward(g, &seq[p], &p, &slot, &w1, 1, gl + (size_t)p * V) == 0;
    }
    TEST_ASSERT(ok, "gpu steps (sliding window, sinks, output bias)");
    float *gg = (float *)malloc((size_t)V * sizeof(float));
    int gqa = ok && gg && vk_model_set_attention(g, VK_ATTN_GQA) == 0;
    for (int p = 0; gqa && p < P; p++) {
        int slot = 1;
        unsigned char w1 = 1;
        gqa = vk_model_forward(g, &seq[p], &p, &slot, &w1, 1, gg) == 0;
    }
    M->state->current_pos = 0;
    for (int p = 0; ok && p < P; p++)
        memcpy(cl + (size_t)p * V, transformer_forward(seq[p], p, &M->config, cpu_weights(M),
                                                       M->state, &M->moe_config, tp),
               (size_t)V * sizeof(float));
    double worst = 0, kl = 0;
    int same_top = 1, ties = 0;
    for (int p = 0; ok && p < P; p++) {
        const float *a = gl + (size_t)p * V, *b = cl + (size_t)p * V;
        double e = rel_l2(a, b, V), k = kl_div(b, a, V);
        if (isnan(e) || e > worst) worst = isnan(worst) ? worst : e;   /* a NaN stays */
        if (k > kl) kl = k;
        /* The argmax counts only where the CPU's top two are farther apart than a near tie. */
        if (argmax(a, V) != argmax(b, V)) {
            if (near_tie(b, V, argmax(b, V), argmax(a, V))) ties++;
            else same_top = 0;
        }
    }
    double bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3;
    printf("  sliding window %d (every other layer), output bias%s: 24-row step and 16 one-row "
           "steps, worst relative L2 %.2e, KL %.2e, argmax %s (%d near ties)\n", WIN,
           sinks ? ", sinks" : "", worst, kl, same_top ? "same" : "differs", ties);
    TEST_ASSERT(ok && worst < bound && same_top,
                "sliding window, sinks and output bias: logits match the CPU at every position");
    if (gqa) {
        double e = rel_l2(gg, cl + (size_t)(P - 1) * V, V);
        printf("  the same on the GQA kernel, position %d: relative L2 %.2e\n", P - 1, e);
        TEST_ASSERT(e < bound && argmax(gg, V) == argmax(cl + (size_t)(P - 1) * V, V),
                    "sliding window, sinks and output bias on the GQA kernel match the CPU");
    } else {
        printf("  (no GQA kernel for this model) GQA window check skipped\n");
    }
    vk_model_free(g);
    for (int i = 0; i < 2; i++)
        if (ws[i]) { ws[i]->bo = keep_bo[i]; ws[i]->attn_sinks = keep_as[i]; }
    M->config = saved;
    free(bias); free(sk); free(bo); free(as); free(gl); free(cl); free(gg);
}

/* Part 23 (row 5-13, 2026-12-21): Granite's logit scale and, where the CPU reference is the
 * wide-head attention (qwen3moe_attention.c, the one that reads the rest, as every Granite,
 * SmolLM3 and Gemma 2 file's is), Granite's residual scale, SmolLM3's NoPE layers (every fourth
 * layer leaves Q and K unrotated) and Gemma 2's attention soft-cap, planted into the test model.
 * Slot 0 takes an 8-row prompt step and 8 one-row steps; every row's logits against the CPU fed
 * the same tokens one at a time. A GPU that drops a scale, rotates a NoPE layer or leaves the
 * scores uncapped is far outside the bound. */
static void part23_granite_nope_softcap(VkCtx *vk, LoadedModel *M, ThreadPool *tp,
                                        const int *toks) {
    enum { P = 16, PR = 8 };
    const Config saved = M->config;
    const int V = M->config.vocab_size, wide = M->moe_config.has_qk_norm;
    M->config.logit_scale = 0.25f;
    if (wide) {
        /* A Granite file keeps its own residual scale: 0.5 planted over Granite 3.3's 0.22 left
         * its residual off range (relative L2 9e-3 alone; A10G, 2026-12-22). A MoE model gets
         * none: the GPU leaves routed experts unscaled, so vk_model_supported refuses
         * Granite-MoE's (planted on Qwen3-0.9B-A0.6B, relative L2 2.75 on llvmpipe and the UHD
         * 630 alike). */
        if (saved.residual_scale <= 0.0f && !M->moe_config.is_moe)
            M->config.residual_scale = 0.5f;
        M->config.nope_step = 4;
        /* Small enough to bend this model's scores, large enough that the four planted pieces
         * together stay inside the f16 prompt GEMMs' rounding: at 2, beside a residual scale of
         * 0.5 to 0.9, Qwen3-0.6B's 8-row step sat 1e-2 to 4.5e-2 from the CPU on Vulkan and on
         * CUDA alike (both f16 inputs with f32 sums; 1.2e-5 with the step on the f32 matvec),
         * at 4 3.4e-3 (A10G, 2026-12-22). Dropping the cap still fails. */
        M->config.attn_softcap = 4.0f;
    }
    float *gl = (float *)malloc((size_t)P * V * sizeof(float));
    char err[256] = "";
    const char *refused = vk_model_supported(&M->config, &M->weights, &M->moe_config);
    TEST_ASSERT(!refused, "the GPU takes the planted Granite scales, NoPE layers and soft-cap");
    if (refused) printf("  %s\n", refused);
    VkModel *g = gl ? vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 1, 64, PR,
                                      err, sizeof(err)) : NULL;
    TEST_ASSERT(g != NULL, "upload the model with Granite's scales, NoPE layers and the soft-cap");
    int seq[P], ps[P], sl[P];
    unsigned char wt[P];
    for (int p = 0; p < P; p++) { seq[p] = toks[p % 8]; ps[p] = p; sl[p] = 0; wt[p] = 1; }
    int ok = g && vk_model_forward(g, seq, ps, sl, wt, PR, gl) == 0;
    for (int p = PR; ok && p < P; p++)
        ok = vk_model_forward(g, &seq[p], &ps[p], &sl[p], &wt[p], 1, gl + (size_t)p * V) == 0;
    TEST_ASSERT(ok, "gpu steps (Granite's scales, NoPE layers, soft-cap)");
    double worst = 0;
    int same_top = 1;
    M->state->current_pos = 0;
    for (int p = 0; ok && p < P; p++) {
        const float *cl = transformer_forward(seq[p], p, &M->config, cpu_weights(M), M->state,
                                              &M->moe_config, tp);
        double e = rel_l2(gl + (size_t)p * V, cl, V);
        if (isnan(e) || e > worst) worst = isnan(worst) ? worst : e;
        if (argmax(gl + (size_t)p * V, V) != argmax(cl, V) &&
            !near_tie(cl, V, argmax(cl, V), argmax(gl + (size_t)p * V, V)))
            same_top = 0;
    }
    double bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3;
    printf("  Granite's logit scale%s: 8-row step and 8 one-row steps, worst relative L2 %.2e "
           "(bound %.0e), argmax %s\n",
           wide ? ", Granite's residual scale, SmolLM3's NoPE layers and Gemma 2's soft-cap" : "",
           worst, bound, same_top ? "same" : "differs");
    TEST_ASSERT(ok && worst < bound && same_top,
                "Granite's scales, NoPE layers and the soft-cap: logits match the CPU at every "
                "position");
    vk_model_free(g);
    M->config = saved;
    free(gl);
}

/* Part 19 (row 5-221, 2026-12-12): the KV export through every layer's own shape. Slot 0
 * steps the 8 prompt tokens; vk_model_kv_read's canonical rows (per position, per layer, K
 * then V of that layer's heads x width) equal the CPU's cache, which the CPU's own steps over
 * the same tokens filled (F32 KV: within the CPU-GPU distance). Then the CPU's rows go into
 * slot 1 with vk_model_kv_write and a step at position 8 there gives the logits of the same
 * step on slot 0. With one shape (every model but Gemma 4) the same layout as before. */
static void part19_kv_io(VkCtx *vk, LoadedModel *M, ThreadPool *tp, const int *toks) {
    enum { P = 8 };
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    char err[256] = "";
    if (mc->has_linear_attn || mc->has_mla || mc->sconv_layers) {
        /* Qwen3.5 (row 5-215): a slot is its full layers' KV and its recurrent state and
         * conv history (LFM2: its short convolutions' history); a per-position export would
         * hand a caller half of it, so the part refuses kv_info, kv_read and kv_write (the
         * host then keeps no checkpoint). MLA's
         * one latent row a position (K = V) has no export form yet either. */
        VkModel *g = vk_model_create(vk, c, &M->weights, mc, 2, 64, P, err, sizeof(err));
        int type = -1;
        size_t bpp = 0;
        unsigned char buf[64] = { 0 };
        TEST_ASSERT(g != NULL, "part 19: upload the recurrent model");
        TEST_ASSERT(g && vk_model_kv_info(g, &type, &bpp) != 0 &&
                        vk_model_kv_read(g, 0, 0, 1, buf) != 0 &&
                        vk_model_kv_write(g, 0, 0, 1, buf) != 0,
                    "part 19: a recurrent part refuses the per-position KV export");
        vk_model_free(g);
        return;
    }
    VkModel *g = vk_model_create(vk, c, &M->weights, mc, 2, 64, P, err, sizeof(err));
    int type = -1;
    size_t bpp = 0;
    TEST_ASSERT(g && vk_model_kv_info(g, &type, &bpp) == 0 && type == VK_KV_F32,
                "part 19: an F32 KV part");
    if (!g || type != VK_KV_F32) { vk_model_free(g); return; }
    const int V = c->vocab_size, L = c->n_layers;
    int ps[P], sl[P];
    unsigned char wt[P];
    for (int p = 0; p < P; p++) { ps[p] = p; sl[p] = 0; wt[p] = p == P - 1; }
    float *a = (float *)malloc((size_t)V * 4), *b = (float *)malloc((size_t)V * 4);
    float *dev = (float *)malloc((size_t)P * bpp), *cpu = (float *)malloc((size_t)P * bpp);
    int ok = a && b && dev && cpu && vk_model_forward(g, toks, ps, sl, wt, P, a) == 0 &&
             vk_model_kv_read(g, 0, 0, P, dev) == 0;
    TEST_ASSERT(ok, "part 19: a prompt step and kv_read");
    /* Step 1: the CPU's cache of the same tokens, in the canonical order. */
    M->state->current_pos = 0;
    for (int p = 0; ok && p < P; p++)
        (void)transformer_forward(toks[p], p, c, cpu_weights(M), M->state, mc, tp);
    const int wide = mc->has_qk_norm && M->state->qwen3moe_key_cache;
    if (!wide && (!M->state->key_cache || M->state->kv_type != KV_TYPE_F32)) {
        printf("  (the CPU KV cache is not F32) kv_read comparison skipped\n");
        free(a); free(b); free(dev); free(cpu);
        vk_model_free(g);
        return;
    }
    const int hd0 = wide ? mc->attn_head_dim : c->dim / c->n_heads;
    size_t at = 0;
    double worst = 0, scale = 0;
    for (int p = 0; ok && p < P; p++)
        for (int l = 0; l < L; l++) {
            if (config_kv_source(c, l) != l) continue;   /* reads an earlier layer's KV */
            const int hd = config_layer_head_dim(c, hd0, wide ? mc->attn_head_dim_swa : 0, l);
            const int nk = wide ? config_layer_kv_heads(c, l) : c->n_kv_heads;
            for (int kv = 0; kv < 2; kv++)
                for (int h = 0; h < nk; h++, at += (size_t)hd) {
                    const float *src =
                        wide ? (kv ? M->state->qwen3moe_value_cache[l]
                                   : M->state->qwen3moe_key_cache[l]) +
                                   ((size_t)h * M->state->max_seq_len + (size_t)p) * hd
                             : (kv ? M->state->value_cache : M->state->key_cache) +
                                   KV_CACHE_IDX(l, h, p, 0, nk, M->state->max_seq_len, hd);
                    memcpy(cpu + at, src, (size_t)hd * 4);
                    for (int d = 0; d < hd; d++) {
                        const double e = fabs((double)dev[at + d] - src[d]);
                        if (e > worst) worst = e;
                        if (fabs(src[d]) > scale) scale = fabs(src[d]);
                    }
                }
        }
    printf("  kv_read: %zu bytes a position, %zu floats laid out, worst |GPU - CPU| %.2e of "
           "%.2e\n", bpp, at / P, worst, scale);
    TEST_ASSERT(ok && at == (size_t)P * bpp / 4,
                "kv_read: every layer's own heads x width, K then V, fill a position");
    /* With cooperative matrices the 8-row prompt step's K and V come from f16-input matmuls. */
    const double kv_bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3;
    TEST_ASSERT(ok && worst <= kv_bound * scale,
                "kv_read: each layer's rows equal the CPU's cache");
    /* Step 2: the CPU's rows into slot 1, then the step at position 8 on both slots. */
    int t8 = argmax(a, V), p8 = P, s0 = 0, s1 = 1;
    unsigned char w1 = 1;
    ok = ok && vk_model_kv_write(g, 1, 0, P, cpu) == 0 &&
         vk_model_forward(g, &t8, &p8, &s0, &w1, 1, a) == 0 &&
         vk_model_forward(g, &t8, &p8, &s1, &w1, 1, b) == 0;
    const double e = ok ? rel_l2(b, a, V) : 1.0;
    printf("  kv_write of the CPU's rows into slot 1: next step relative L2 %.2e vs slot 0\n", e);
    TEST_ASSERT(ok && e < kv_bound && argmax(a, V) == argmax(b, V),
                "kv_write: a slot written with the CPU's KV steps as the GPU's own");
    free(a); free(b); free(dev); free(cpu);
    vk_model_free(g);
}

/* Plain English prompts: the first is the test's prompt, and part 13 runs
 * one sequence from each. */
static const char *const prompt_texts[] = {
    "The capital of France is Paris, and the capital of Italy is Rome.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "She opened the window and listened to the rain on the roof.",
    "To bake bread, mix flour, water, salt and yeast, then let it rise.",
    "The first computers filled whole rooms and used vacuum tubes.",
    "In the morning the market fills with farmers selling fruit.",
    "A triangle has three sides, and its angles add up to 180 degrees.",
    "He wrote a short letter to his brother, who lived far away.",
};

/* The first 8 tokens of text in the model's own tokenizer, with BOS first
 * where the model adds one (as the CLI does).
 * Ids written for one vocabulary are junk in another: SmolLM2's ids for
 * this text decode on Gemma 3 to '<eos>', byte tokens and word pieces,
 * an input so far off the model's distribution that the 8-bit KL checks
 * read 0.37-0.63 nats where real text gives 1.6e-3. Returns 0, or -1 when
 * the model's tokenizer does not load or gives fewer than 8 tokens. */
static int prompt_tokens(LoadedModel *M, const char *text, int toks[8]) {
    static Tokenizer T;
    memset(&T, 0, sizeof(T));
    int ids[64], n = 0;
    if (tokenizer_load_from_gguf(&T, &M->gguf_hdr) == TN_OK) {
        int bos = M->config.bos_token_id >= 0 ? M->config.bos_token_id : T.bos_token_id;
        if (T.add_bos_token && bos >= 0) ids[n++] = bos;
        int k = tokenizer_encode(&T, text, strlen(text), ids + n, 64 - n);
        n = k < 0 ? 0 : n + k;
    }
    if (T.vocab) tokenizer_free(&T);
    if (n < 8) return -1;
    memcpy(toks, ids, 8 * sizeof(int));
    return 0;
}


/* Part 13: the 8-bit KV cache (VK_KV_Q8, --kv-type i8 on the GPU) with f32
 * activations. An 8-bit cache moves logits by more than accumulation
 * order, so the reference is the CPU's own 8-bit cache (--kv-type i8: one
 * scale per head row, where the GPU has one per 32 elements): both read
 * every position quantized, the newest included, and both are scored
 * against the CPU's F32 cache on the same KV8_SEQS sequences of KV8_POS
 * tokens (the first 8 tokens of one of prompt_texts, then the F32
 * reference's greedy tokens), each in a slot of its own on the GPU. With
 * each attention kernel the GPU must be no further off than the CPU's 8-bit
 * path: the median of the per-position KL divergences within 2x the CPU's
 * plus 1e-4, and argmax agreement with the F32 reference over all
 * sequences at least the CPU's less 5% of the positions. Not the mean: one
 * position can decide the mean of a heavy-tailed KL. On 40 wikitext chunks of 512 (20,480
 * positions, Qwen2.5-0.5B Q8_0, 2026-12-06, row 5-144) the GPU's mean KL is
 * 0.73x the CPU's, yet one 40-position prompt read 2.1x, from its position
 * 1 alone (0.34 nats against 0.013). Drawing sequences from those chunks
 * (2000 draws), a mean over 1 sequence x 40 positions fails the 2x check
 * falsely 7.7% of the time (13% with the two caches swapped); the median
 * over 8 x 40 fails 0.0-0.1% of the time either way. Argmax agreement on
 * 40 chunks x 40 positions is 86.06% for both caches, and "at least the
 * CPU's less 2 in each of 8 sequences" fails falsely 70% of the time
 * (86% swapped); the total less 16 of 320, 0.8% (0.3%).
 * Then the first prompt as one 8-row step (attn_rows.comp) in another slot:
 * its last logits as its one-row step's at position 7, as part 2. */
#define KV8_SEQS 8
#define KV8_POS 40
/* Relative L2 between part 13's prompt step and its one-row steps. A K or
 * V element near a rounding boundary of its 8-bit code flips by a whole
 * code (1/127 of its block's largest) when the summation order differs,
 * so the bound is wider than part 2's. Measured 2026-11-29 on SmolLM2-135M
 * and 1.7B Q8_0: 1.4e-3 / 3.2e-3 on an Iris Xe, 1.5e-2 / 8.0e-3 on an RTX
 * 3070 Ti (cooperative matrices: f16 activations at 8 rows). */
#define KV8_STEP_L2 5e-2

/* Median of v[0..n) (sorts v). */
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void part13_kv8(VkCtx *vk, LoadedModel *M, ThreadPool *tp, const int *toks) {
    enum { S = KV8_SEQS, P = KV8_POS };
    char err[256] = "";
    int V = M->config.vocab_size;
    const MoEConfig *mc = &M->moe_config;
    if ((M->config.dim / M->config.n_heads) % 32) {
        printf("  (head width not a multiple of 32: no 8-bit KV) 8-bit KV comparison skipped\n");
        return;
    }
    /* The wide-head (QK-norm) attention keeps the CPU's cache in F32
     * whatever --kv-type says (kv_strategy.c): there is no CPU 8-bit cache
     * to hold the GPU's to. */
    if (mc->has_qk_norm || mc->has_linear_attn || mc->sconv_layers) {
        printf("  (the CPU keeps this model's KV in F32: no 8-bit reference) "
               "8-bit KV comparison skipped\n");
        return;
    }
    /* Absorbed MLA's latent rows are F32 on the CPU and F16 at most on the GPU (an 8-bit KV
     * request takes F16: part_shape). */
    if (mc->has_mla) {
        printf("  (MLA's latent KV is not 8-bit on either device) 8-bit KV comparison skipped\n");
        return;
    }
    float *ref = (float *)malloc((size_t)P * V * sizeof(float));
    float *gl = (float *)malloc((size_t)2 * V * sizeof(float));
    static double kl_cpu[S * P], kl_gpu[2][S * P];
    int agree_cpu[S] = { 0 }, agree_gpu[2][S] = { { 0 } }, has[2], ok = 1, t0[8];
    RunState s8;
    memset(&s8, 0, sizeof(s8));
    KVStrategyOptions o = { 0, 0.0f, KV_TYPE_I8, NULL, 0 };
    kv_strategy_set_options(&o);
    TernaryError se = run_state_alloc_model(&s8, &M->config, mc, 64);
    kv_strategy_set_options(NULL);
    unsetenv("DAVROS_VK_KV");
    VkModel *g = vk_model_create_range(vk, &M->config, &M->weights, &M->moe_config, 0,
                                       M->config.n_layers, S + 1, 64, 8, VK_KV_Q8, err,
                                       sizeof(err));
    setenv("DAVROS_VK_KV", "f32", 1);
    TEST_ASSERT(ref && gl && se == TN_OK && s8.kv_type == KV_TYPE_I8,
                "the CPU's 8-bit KV reference state");
    TEST_ASSERT(g != NULL && vk_model_kv_kind(g) == VK_KV_Q8, "upload the model (8-bit KV)");
    if (!ref || !gl || se != TN_OK || !g) {
        free(ref); free(gl);
        if (se == TN_OK) run_state_free_model(&s8, &M->config, mc);
        vk_model_free(g);
        return;
    }
    has[0] = vk_model_set_attention(g, VK_ATTN_HEAD) == 0;
    has[1] = vk_model_set_attention(g, VK_ATTN_GQA) == 0;   /* no kernel for groups above 8 */
    for (int q = 0; q < S && ok; q++) {
        /* Step 1: sequence q on the CPU from position 0: the F32 cache (the
         * reference, whose greedy tokens continue the prompt) and the 8-bit
         * cache. */
        int seq[P];
        if (prompt_tokens(M, prompt_texts[q], seq) != 0) memcpy(seq, toks, 8 * sizeof(int));
        if (q == 0) memcpy(t0, seq, sizeof(t0));
        M->state->current_pos = 0;
        s8.current_pos = 0;
        for (int p = 0; p < P; p++) {
            float *r = ref + (size_t)p * V;
            if (p >= 8) seq[p] = argmax(r - V, V);
            memcpy(r, transformer_forward(seq[p], p, &M->config, cpu_weights(M), M->state,
                                          &M->moe_config, tp),
                   (size_t)V * sizeof(float));
            const float *c8 = transformer_forward(seq[p], p, &M->config, cpu_weights(M), &s8,
                                                  &M->moe_config, tp);
            kl_cpu[q * P + p] = kl_div(r, c8, V);
            agree_cpu[q] += argmax(c8, V) == argmax(r, V);
        }
        /* Step 2: the same sequence on the GPU in slot q with each attention
         * kernel, one row per step: a step of more rows may run the
         * projections on other kernels (f16 activations on cooperative
         * matrices past 4 rows), which is not what this part measures. */
        for (int kind = 0; kind < 2 && ok; kind++) {
            if (!has[kind]) continue;
            vk_model_set_attention(g, kind == 0 ? VK_ATTN_HEAD : VK_ATTN_GQA);
            for (int p = 0; p < P && ok; p++) {
                unsigned char want = 1;
                ok = vk_model_forward(g, &seq[p], &p, &q, &want, 1, gl) == 0;
                const float *r = ref + (size_t)p * V;
                kl_gpu[kind][q * P + p] = ok ? kl_div(r, gl, V) : 0;
                agree_gpu[kind][q] += ok && argmax(gl, V) == argmax(r, V);
                if (kind == 0 && q == 0 && p == 7) memcpy(gl + V, gl, (size_t)V * sizeof(float));
            }
        }
    }
    run_state_free_model(&s8, &M->config, mc);
    TEST_ASSERT(ok, "gpu steps (8-bit KV)");
    /* Step 3: the medians, and argmax agreement per sequence. */
    double med_cpu = ok ? median(kl_cpu, S * P) : 0;
    for (int kind = 0; kind < 2 && ok; kind++) {
        if (!has[kind]) continue;
        int tot_gpu = 0, tot_cpu = 0;
        for (int q = 0; q < S; q++) {
            tot_gpu += agree_gpu[kind][q];
            tot_cpu += agree_cpu[q];
        }
        double med_gpu = median(kl_gpu[kind], S * P);
        printf("  8-bit KV cache, %s attention, %d sequences x %d steps vs F32 KV: GPU median "
               "KL %.2e nats, argmax %d/%d; CPU i8 KV %.2e, %d/%d\n",
               kind ? "GQA-grouped" : "per-head", S, P, med_gpu, tot_gpu, S * P, med_cpu,
               tot_cpu, S * P);
        TEST_ASSERT(med_gpu <= 2 * med_cpu + 1e-4,
                    "8-bit KV: GPU's median KL within 2x the CPU i8 cache's");
        TEST_ASSERT(tot_gpu >= tot_cpu - S * P / 20,
                    "8-bit KV: GPU argmax agrees with F32 about as often as the CPU's");
    }
    if (ok && has[0]) {
        /* The first sequence's prompt (the test's) as one 8-row step in
         * slot S, against its per-head one-row step at position 7. */
        int ps[8], sl[8];
        unsigned char wt[8];
        for (int i = 0; i < 8; i++) { ps[i] = i; sl[i] = S; wt[i] = i == 7; }
        vk_model_set_attention(g, VK_ATTN_HEAD);
        TEST_ASSERT(vk_model_forward(g, t0, ps, sl, wt, 8, gl) == 0,
                    "gpu 8-row prompt step (8-bit KV)");
        double e = rel_l2(gl, gl + (size_t)V, V);
        printf("  8-bit KV cache, 8-row prompt step: relative L2 %.2e vs one-row steps "
               "(bound %.0e)\n", e, KV8_STEP_L2);
        TEST_ASSERT(e < KV8_STEP_L2 && argmax(gl, V) == argmax(gl + (size_t)V, V),
                    "8-bit KV: a prompt step matches one-row steps");
    }
    free(ref); free(gl);
    vk_model_free(g);
}
static void part8_kv16(VkCtx *vk, LoadedModel *M, ThreadPool *tp, const int *toks) {
    char err[256] = "";
    if (!M->state->key_cache || !M->state->value_cache) {
        printf("  (the CPU KV cache is not F32) F16 KV cache comparison skipped\n");
        return;
    }
    unsetenv("DAVROS_VK_KV");
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 1, 64, 1, err, sizeof(err));
    setenv("DAVROS_VK_KV", "f32", 1);
    TEST_ASSERT(g != NULL, "upload the model (F16 KV)");
    if (!g) return;
    TEST_ASSERT(vk_model_kv_kind(g) == VK_KV_F16, "the default KV cache is F16");
    part8_run(g, M, tp, toks, VK_ATTN_HEAD);
    if (vk_model_set_attention(g, VK_ATTN_GQA) == 0)   /* no kernel for groups above 8 */
        part8_run(g, M, tp, toks, VK_ATTN_GQA);
    vk_model_free(g);
}

/* Part 9's comparison on a model with KV of kind kv (VK_KV_*), with the
 * caller's DAVROS_VK_IDOT=1. */
static void part9_run(VkCtx *vk, const LoadedModel *M, int kv) {
    enum { S = 16, P = 12, C = 9, R = S + C };
    char err[256] = "";
    int V = M->config.vocab_size;
    /* A 17th slot takes a C-row prompt chunk in every step after the
     * first, as the server mixes a prompt into the decode rows: steps of
     * R rows, past 16, ending in a partial 16-row pass (25 rows: one full
     * pass and a 9-row one; under the 32-row bound of a device with
     * matmul_q8, where a longer step changes kernels). */
    VkModel *g = vk_model_create_range(vk, &M->config, &M->weights, &M->moe_config, 0,
                                       M->config.n_layers, S + 1, P * C, R, kv, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (16 slots)");
    float *all = (float *)malloc((size_t)S * P * V * sizeof(float));
    float *one = (float *)malloc((size_t)V * sizeof(float));
    float *step = (float *)malloc((size_t)(S + 1) * V * sizeof(float));
    if (!g || !all || !one || !step) { free(all); free(one); free(step); vk_model_free(g); return; }
    /* The chunk keeps the step on the 16 rows' kernels: a trellis model's
     * projections leave trellis_mv past 16 rows, so its steps stay at 16. */
    int c = vk_model_same_kernel_rows(g, S) - S;
    if (c > C) c = C;
    int tk[R], ps[R], sl[R];
    unsigned char wt[R];
    for (int p = 0; p < P; p++) {
        for (int s = 0; s < S; s++) {
            tk[s] = 1 + (37 * s + 11 * p) % 1000; ps[s] = p; sl[s] = s; wt[s] = 1;
        }
        int n = S;
        for (int i = 0; p > 0 && i < c; i++, n++) {
            tk[n] = 2 + (13 * i + 5 * p) % 900; ps[n] = (p - 1) * c + i; sl[n] = S;
            wt[n] = i == c - 1;
        }
        TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, n, step) == 0,
                    "gpu 16-row and 25-row steps");
        memcpy(all + (size_t)p * S * V, step, (size_t)S * V * sizeof(float));
    }
    double worst = 0;
    int exact = 0;
    for (int s = 0; s < S; s++)
        for (int p = 0; p < P; p++) {
            int t = 1 + (37 * s + 11 * p) % 1000;
            unsigned char w1 = 1;
            TEST_ASSERT(vk_model_forward(g, &t, &p, &s, &w1, 1, one) == 0, "gpu 1-row step");
            const float *ref = all + ((size_t)p * S + s) * V;
            double e = max_diff(one, ref, V);
            if (e > worst) worst = e;
            exact += memcmp(one, ref, (size_t)V * sizeof(float)) == 0;
        }
    printf("  batch invariance (8-bit activations, %s KV): 16- and %d-row vs 1-row steps, "
           "max |logit diff| %.2e of the range, %d/%d steps bit-identical\n",
           vk_model_kv_kind(g) == VK_KV_Q8 ? "8-bit" : "F16", S + c, worst, exact, S * P);
    TEST_ASSERT(exact == S * P, "batch invariance: a row's logits in a 16-row or longer step "
                                "have the bits of its 1-row logits");
    free(all); free(one); free(step);
    vk_model_free(g);
}

/* Part 9: batch invariance on the default decode path of a Q8_0 model
 * (8-bit activations, F16 KV). 16 slots each take P tokens of their own,
 * first in steps of one row per slot, all but the first with a 9-row
 * prompt chunk of a 17th slot (25 rows: steps past 16 rows stay on
 * matvec_q8, 2026-11-29, a full pass and a partial one), then each slot
 * alone in 1-row steps: a row's
 * logits must have the same bits whatever the other rows (every kernel on
 * the path works per row, and matvec_q8 sums in the same order for every
 * pass width). NB: F16 and F32 weights are not batch
 * invariant where the device has cooperative matrices: steps of more than
 * 4 rows take matmul_cm, which rounds activations to f16, and fewer take
 * matvec. Trellis projections run trellis_mv up to 16 rows, which works
 * per row too (2026-11-23). Skipped for models whose projections are not
 * all Q8_0 or trellis, and on
 * devices without the 8-bit path (no integer dots or no subgroup size
 * control). */
static void part9_batch_invariance(const LoadedModel *M) {
    char err[256] = "";
    for (int l = 0; l < M->config.n_layers; l++) {
        const TransformerWeights *w = &M->weights;
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                           w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        for (int i = 0; i < 7; i++)
            if (t[i] != WEIGHT_TYPE_Q8_0 && t[i] != WEIGHT_TYPE_Q8_0_R16 &&
                t[i] != WEIGHT_TYPE_TRELLIS) {
                printf("  (projections not all Q8_0 or trellis) batch invariance skipped\n");
                return;
            }
    }
    const char *dv = getenv("DAVROS_VK_DEVICE");
    setenv("DAVROS_VK_IDOT", "1", 1);
    unsetenv("DAVROS_VK_KV");
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    /* The 8-bit path needs a required subgroup size too (vk_model.c), as
     * test_vk_ops checks it. Without it Q8_0 takes the f32-activation
     * kernels, which are not batch invariant with cooperative matrices
     * (matvec up to 4 rows, matmul_cm_s at 16). */
    uint32_t sg_lo = 0, sg_hi = 0;
    if (vk) vk_subgroup_range(vk, &sg_lo, &sg_hi);
    if (vk && !(vk_has_idot(vk) && sg_lo > 0)) {
        printf("  (no integer dots or no subgroup size control: Q8_0 runs on f32 activations) "
               "batch invariance skipped\n");
        setenv("DAVROS_VK_IDOT", "0", 1);
        setenv("DAVROS_VK_KV", "f32", 1);
        vk_close(vk);
        return;
    }
    /* The default F16 cache, then the 8-bit one (head widths of 32s). */
    part9_run(vk, M, VK_KV_DEFAULT);
    if ((M->config.dim / M->config.n_heads) % 32 == 0) part9_run(vk, M, VK_KV_Q8);
    setenv("DAVROS_VK_IDOT", "0", 1);
    setenv("DAVROS_VK_KV", "f32", 1);
    vk_close(vk);
}
/* Part 10: a step mixing prompt runs and a lone row (2026-11-19): slot 0
 * prefills the 8 prompt tokens (one run: attn_rows), then one step holds
 * slot 1's tokens 0-9 (a run), slot 0's position 8 (a lone row: attn
 * through the row map) and slot 1's tokens 10-19 (a run that continues
 * the first from another block, so its history spans both). The lone row
 * and slot 1's last row against the CPU fed the same tokens; 21 rows run on
 * cooperative matrices where the device has them, so the bound is as in
 * part 4. */
static void part10_mixed_runs(VkCtx *vk, LoadedModel *M, ThreadPool *tp, const int *toks, const int *seq) {
    char err[256] = "";
    int V = M->config.vocab_size;
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 2, 64, 24, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (mixed runs)");
    if (!g) return;
    float *ref0 = (float *)malloc((size_t)V * sizeof(float)), *ref1 = (float *)malloc((size_t)V * sizeof(float));
    float *gl = (float *)malloc((size_t)2 * V * sizeof(float));
    const int lone = 4649;
    int tk[21], ps[21], sl[21];
    unsigned char wt[21];
    for (int i = 0; i < 8; i++) { ps[i] = i; sl[i] = 0; wt[i] = 0; }
    TEST_ASSERT(vk_model_forward(g, toks, ps, sl, wt, 8, NULL) == 0, "gpu 8-row prefill (slot 0)");
    for (int i = 0; i < 21; i++) {
        int j = i < 10 ? i : i - 1;   /* slot 1's token index */
        tk[i] = i == 10 ? lone : seq[j];
        ps[i] = i == 10 ? 8 : j;
        sl[i] = i == 10 ? 0 : 1;
        wt[i] = i == 10 || i == 20;
    }
    TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, 21, gl) == 0, "gpu mixed step");
    /* The CPU reference after the GPU steps, as in part 5. */
    M->state->current_pos = 0;
    for (int p = 0; p < 9; p++)
        memcpy(ref0, transformer_forward(p < 8 ? toks[p] : lone, p, &M->config, cpu_weights(M), M->state,
                                         &M->moe_config, tp), (size_t)V * sizeof(float));
    M->state->current_pos = 0;
    for (int p = 0; p < 20; p++)
        memcpy(ref1, transformer_forward(seq[p], p, &M->config, cpu_weights(M), M->state, &M->moe_config, tp),
               (size_t)V * sizeof(float));
    double bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3;
    double e0 = rel_l2(gl, ref0, V), e1 = rel_l2(gl + V, ref1, V);
    /* The lone row's history, slot 0's 8-row prefill, ran on cooperative matrices (f16
     * inputs) where the device has them. A recurrent state (Gated DeltaNet) carries that
     * rounding into every later row: on the tiny qwen35moe one-row steps put the lone row
     * 8e-6 from the CPU, the 8-row prefill 1.7e-2. So the mix is checked against the same
     * history on the GPU without it (that prefill, then one 1-row step) at the bound, and
     * a recurrent model's lone row against the CPU at 5e-2 there, a fixed bound that the
     * device's own error does not set. */
    float *solo = (float *)malloc((size_t)V * sizeof(float));
    VkModel *h = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 2, 64, 24, err,
                                 sizeof(err));
    int one = lone, p1 = 8, s1 = 0;
    unsigned char w1 = 1;
    for (int i = 0; i < 8; i++) { ps[i] = i; sl[i] = 0; wt[i] = 0; }
    const int ok = solo && h && vk_model_forward(h, toks, ps, sl, wt, 8, NULL) == 0 &&
                   vk_model_forward(h, &one, &p1, &s1, &w1, 1, solo) == 0;
    TEST_ASSERT(ok, "gpu 8-row prefill and a 1-row step (the lone row's history alone)");
    vk_model_free(h);
    const double es = ok ? rel_l2(gl, solo, V) : 1.0, eh = ok ? rel_l2(solo, ref0, V) : 1.0;
    const double b0 = moe_is_recurrent(&M->moe_config) && vk_has_coopmat(vk) ? 5e-2 : bound;
    printf("  mixed runs and a lone row: lone row relative L2 %.2e vs the same history alone "
           "(%.2e from the CPU), %.2e vs the CPU (bound %.0e); run's last row %.2e\n", es, eh, e0,
           b0, e1);
    TEST_ASSERT(es < bound && argmax(gl, V) == argmax(solo, V),
                "mixed step: the lone row matches its history run alone");
    TEST_ASSERT(e0 < b0 && argmax(gl, V) == argmax(ref0, V),
                "mixed step: the lone row matches the CPU");
    TEST_ASSERT(e1 < bound && argmax(gl + V, V) == argmax(ref1, V), "mixed step: the split run matches the CPU");
    free(solo);
    free(ref0); free(ref1); free(gl);
    vk_model_free(g);
}
/* Part 15 (2026-12-04, row 5-113): a MoE model's decode rows run the experts on moe_mv and its
 * prompt rows on moe_mm, two kernels whose sums may differ in their last bits (moe_mm is not
 * `precise`). same_kernel_rows must stop a 1-row step's run before the step size where the
 * experts move to moe_mm, and one slot's logits at one position, from a 1-row step and from
 * the last row of a 24-row prompt step, must still agree within part 2's bound for a prompt
 * step against one-row steps (1e-2 with cooperative matrices, whose 24-row step also runs the
 * dense matmuls on f16 inputs; 1e-3 without), with the same argmax. */
static void part15_moe_boundary(LoadedModel *M) {
    enum { P = 24 };
    const MoEConfig *mc = &M->moe_config;
    if (!mc->is_moe) {
        printf("  (not a MoE model) part 15 skipped: the experts' switch of kernels\n");
        return;
    }
    char err[256] = "";
    const char *dv = getenv("DAVROS_VK_DEVICE");
    int V = M->config.vocab_size;
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    VkModel *g = vk ? vk_model_create(vk, &M->config, &M->weights, mc, 2, 64, P, err, sizeof(err))
                    : NULL;
    TEST_ASSERT(g != NULL, "upload the model (MoE boundary)");
    if (!g) { vk_close(vk); return; }
    /* moe_mv takes up to 16 entries (vk_model.c's MOE_MV_ENTRIES): rows x top-k. */
    int mv_rows = 16 / mc->num_experts_per_tok;
    int lim = vk_model_same_kernel_rows(g, 1);
    char what[160];
    snprintf(what, sizeof(what), "MoE boundary: a 1-row step's kernel run ends at %d rows, "
             "within moe_mv's %d", lim, mv_rows);
    TEST_ASSERT(lim <= mv_rows, what);
    float *a = (float *)malloc((size_t)V * sizeof(float));   /* the one wanted row */
    float *b = (float *)malloc((size_t)V * sizeof(float));
    int tk[P], ps[P], sl[P];
    unsigned char wt[P];
    for (int i = 0; i < P; i++) {
        tk[i] = 1 + (i * 37) % 1000; ps[i] = i; sl[i] = 0; wt[i] = i == P - 1;
    }
    int ok = a && b && vk_model_forward(g, tk, ps, sl, wt, P, a) == 0;
    /* Slot 1: the same tokens one row a step; its last step's logits. */
    for (int i = 0; ok && i < P; i++) {
        unsigned char w1 = i == P - 1;
        int s1 = 1;
        ok = vk_model_forward(g, &tk[i], &ps[i], &s1, &w1, 1, b) == 0;
    }
    double e = ok ? rel_l2(b, a, V) : 1.0, bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3;
    snprintf(what, sizeof(what), "MoE boundary: position %d's logits from a 1-row step (moe_mv) "
             "and a %d-row step (moe_mm): rel L2 %.1e (bound %.0e), argmax", P - 1, P, e, bound);
    TEST_ASSERT(ok && e < bound && argmax(a, V) == argmax(b, V), what);
    printf("  MoE boundary: a 1-row step's run ends at %d rows (moe_mv to %d); 1-row against "
           "%d-row logits rel L2 %.1e\n", lim, mv_rows, P, e);
    free(a); free(b);
    vk_model_free(g); vk_close(vk);
}

/* Part 12: draft rows do not change other rows (ROADMAP 3.7/3.18,
 * 2026-11-21). On the server's default kernels (integer dots where the
 * device has them, F16 KV), k decode rows (k slots at one position) run
 * alone, then again with draft rows after slot 0's decode row, as many as
 * vk_model_same_kernel_rows allows (at most 8). Each decode row's logits
 * must have the same bits in both steps, with the per-head attention and
 * with the GQA split-K kernel. Before the fix the decode row and three
 * drafts formed a run for attn_rows.comp, and the GQA split followed the
 * step's row count, so the bits differed. */
static void part12_drafts(LoadedModel *M) {
    enum { S = 3, P = 300, R = 32 };   /* P: three 128-position chunks, where the old GQA split followed n */
    char err[256] = "";
    if (moe_is_recurrent(&M->moe_config)) {
        printf("  (a recurrent state advances at each step: a decode row does not run twice at "
               "one position without a rollback) drafts skipped\n");
        return;
    }
    const char *dv = getenv("DAVROS_VK_DEVICE");
    int V = M->config.vocab_size;
    unsetenv("DAVROS_VK_IDOT");
    unsetenv("DAVROS_VK_KV");
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    VkModel *g = vk ? vk_model_create(vk, &M->config, &M->weights, &M->moe_config, S, 2 * P, R, err, sizeof(err)) : NULL;
    setenv("DAVROS_VK_IDOT", "0", 1);
    setenv("DAVROS_VK_KV", "f32", 1);
    TEST_ASSERT(g != NULL, "upload the model (drafts)");
    float *a = (float *)malloc((size_t)R * V * sizeof(float)), *b = (float *)malloc((size_t)R * V * sizeof(float));
    int tk[R], ps[R], sl[R];
    unsigned char wt[R];
    for (int kind = 0; g && a && b && kind < 2; kind++) {
        if (vk_model_set_attention(g, kind == 0 ? VK_ATTN_HEAD : VK_ATTN_GQA) != 0) continue;
        const char *what = kind == 0 ? "per-head attention" : "GQA split-K";
        /* Each slot's prompt: P rows, the last one wanting logits. */
        for (int s = 0; s < S; s++) {
            for (int i0 = 0; i0 < P; i0 += R) {
                int n = P - i0 < R ? P - i0 : R;
                memset(wt, 0, sizeof(wt));
                wt[n - 1] = i0 + n == P;
                for (int i = 0; i < n; i++) {
                    tk[i] = 1 + (31 * (i0 + i) + 7 * s) % 900; ps[i] = i0 + i; sl[i] = s;
                }
                TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, n, a) == 0, "drafts: prompt step");
            }
        }
        for (int k = 1; k <= S; k += S - 1) {
            int lim = vk_model_same_kernel_rows(g, k), d = lim - k > 8 ? 8 : lim - k;
            if (d < 1) { printf("  drafts (%s, %d rows): no room for a draft row\n", what, k); continue; }
            for (int s = 0; s < k; s++) { tk[s] = 500 + s; ps[s] = P; sl[s] = s; wt[s] = 1; }
            TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, k, a) == 0, "drafts: decode step alone");
            /* Slot 0's decode row, its d drafts, then the other slots' rows. */
            int n = 0;
            for (int s = 0; s < k; s++) {
                tk[n] = 500 + s; ps[n] = P; sl[n] = s; wt[n] = 1; n++;
                for (int j = 1; s == 0 && j <= d; j++) { tk[n] = 600 + j; ps[n] = P + j; sl[n] = 0; wt[n] = 1; n++; }
            }
            TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, n, b) == 0, "drafts: decode step with drafts");
            int same = 1;
            for (int s = 0; s < k; s++)
                same &= memcmp(a + (size_t)s * V, b + (size_t)(s == 0 ? 0 : s + d) * V, (size_t)V * sizeof(float)) == 0;
            printf("  drafts (%s): %d decode rows alone and with %d drafts (step of %d, limit %d): %s\n", what, k,
                   d, n, lim, same ? "same bits" : "DIFFER");
            TEST_ASSERT(same, "a decode row's logits do not depend on draft rows in its step");
        }
    }
    free(a); free(b);
    vk_model_free(g);
    vk_close(vk);
}
/* Part 12b (2026-11-30): a decode step of 40 rows that drafts grow past
 * one classifier pass (64 rows), to vk_model_same_kernel_rows(40) rows at
 * most: 30 draft rows of other slots first, then the 40 decode rows, so
 * decode rows 34-39 land in the second pass. Their logits must keep the
 * bits of the 40-row step alone. Run on the device's default kernels
 * (q8mm 0) and with integer dots and matmul_q8 forced on (q8mm 1: past 32
 * rows, where the integer-dot pipelines exist; skipped on a GPU whose integer
 * dots are emulated). Skipped when the 40-row step's kernels
 * stop short of 65 rows (cooperative matrices: matmul_cm_s ends at 64). */
static void part12b_wide_drafts(LoadedModel *M, int q8mm) {
    enum { D = 40, X = 30, R = D + X };
    char err[256] = "";
    const char *dv = getenv("DAVROS_VK_DEVICE");
    int V = M->config.vocab_size;
    if (q8mm) {
        /* A GPU whose integer dots are emulated (vk.c leaves them off unless forced: a UHD
         * 630's 70-row step took 17-20 s of i915's 20 s request timeout with Qwen3-0.6B, and
         * failed when the host was loaded, row 1-13) never runs matmul_q8 unforced; llvmpipe
         * still covers the forced path. */
        unsetenv("DAVROS_VK_IDOT");
        VkCtx *pv = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
        const int run = pv && (vk_has_idot(pv) || vk_is_cpu_device(pv));
        if (pv) vk_close(pv);
        if (!run) {
            printf("  (integer dots emulated on this GPU) wide drafts with matmul_q8 forced "
                   "skipped\n");
            setenv("DAVROS_VK_IDOT", "0", 1);
            return;
        }
        setenv("DAVROS_VK_IDOT", "1", 1);
        setenv("DAVROS_VK_Q8MM", "1", 1);
    }
    else unsetenv("DAVROS_VK_IDOT");
    unsetenv("DAVROS_VK_KV");
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    VkModel *g = vk ? vk_model_create(vk, &M->config, &M->weights, &M->moe_config, R, 8, R, err,
                                      sizeof(err))
                    : NULL;
    unsetenv("DAVROS_VK_Q8MM");
    setenv("DAVROS_VK_IDOT", "0", 1);
    setenv("DAVROS_VK_KV", "f32", 1);
    const char *what = q8mm ? "matmul_q8 forced" : "default kernels";
    TEST_ASSERT(g != NULL, "upload the model (70 slots)");
    int lim = g ? vk_model_same_kernel_rows(g, D) : 0;
    if (g && lim < R) {
        printf("  (%s: a %d-row step's kernels end at %d rows) wide drafts skipped\n", what, D,
               lim);
        vk_model_free(g);
        vk_close(vk);
        return;
    }
    float *a = (float *)malloc((size_t)R * V * sizeof(float));
    float *b = (float *)malloc((size_t)R * V * sizeof(float));
    int tk[R], ps[R], sl[R];
    unsigned char wt[R];
    if (g && a && b) {
        for (int i = 0; i < D; i++) {
            tk[i] = 1 + (37 * i) % 1000; ps[i] = 0; sl[i] = i; wt[i] = 1;
        }
        TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, D, a) == 0, "wide drafts: 40-row step");
        for (int i = 0; i < X; i++) {
            tk[i] = 3 + (11 * i) % 900; ps[i] = 0; sl[i] = D + i; wt[i] = 1;
        }
        for (int i = 0; i < D; i++) {
            tk[X + i] = 1 + (37 * i) % 1000; ps[X + i] = 0; sl[X + i] = i; wt[X + i] = 1;
        }
        TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, R, b) == 0, "wide drafts: 70-row step");
        int first = 0, second = 0;
        for (int i = 0; i < D; i++) {
            int eq = memcmp(a + (size_t)i * V, b + (size_t)(X + i) * V,
                            (size_t)V * sizeof(float)) == 0;
            if (X + i < 64) first += eq; else second += eq;
        }
        printf("  wide drafts (%s, limit %d): decode rows in the first classifier pass %d/%d, "
               "in the second %d/%d bit-identical\n", what, lim, first, 64 - X, second, R - 64);
        TEST_ASSERT(first == 64 - X && second == R - 64,
                    "a decode row's logits keep their bits whichever classifier pass it lands in");
    }
    free(a); free(b);
    vk_model_free(g);
    vk_close(vk);
}

/* vk_q4k_unpack_x8 inverts the loader's tn_q4k_repack_x8 byte for byte on
 * random data (24 rows of 512): the model parts compare the GPU against a
 * CPU reference that unpacks through the same function, so they cannot see
 * an unpack bug. No device needed. */
static void q4k_unpack_roundtrip(void) {
    enum { D = 24, N = 512, NB = N / 256, ROW = NB * 144 };
    unsigned char *raw = (unsigned char *)malloc((size_t)D * ROW);
    unsigned char *back = (unsigned char *)malloc((size_t)D * ROW);
    TnQ4KX8Block *x8 = (TnQ4KX8Block *)malloc((size_t)(D / 8) * NB * sizeof(TnQ4KX8Block));
    TEST_ASSERT(raw && back && x8 && sizeof(TnQ4KX8Block) == 1152, "Q4_K x8 buffers");
    if (!raw || !back || !x8) { free(raw); free(back); free(x8); return; }
    unsigned v = 12345;
    for (size_t i = 0; i < (size_t)D * ROW; i++) {
        v = v * 1103515245u + 12345u;
        raw[i] = (unsigned char)(v >> 16);
    }
    for (int g = 0; g < D / 8; g++) {
        const uint8_t *rows[8];
        for (int r = 0; r < 8; r++) rows[r] = raw + (size_t)(g * 8 + r) * ROW;
        tn_q4k_repack_x8(x8 + (size_t)g * NB, rows, NB);
    }
    vk_q4k_unpack_x8(back, (const unsigned char *)x8, N, D);
    TEST_ASSERT(memcmp(raw, back, (size_t)D * ROW) == 0, "vk_q4k_unpack_x8 inverts tn_q4k_repack_x8");
    free(raw); free(back); free(x8);
}

/* vk_to_q8_0 on random blocks of every type it takes, against the host's
 * dequantizer: Q4_0 and Q5_0 give exactly the source values, the others
 * each value within half a Q8_0 step of its block (amax / 254) plus the
 * f16 rounding of the scale. No device needed (the host's dequantizer only). */
/* supported_refusals' model: a small dense F32 model vk_model_supported
 * takes (c, w, mc), and the same with routed experts (wm, moe). Static
 * storage: the pointers stay valid after the call. */
enum { SR_L = 2, SR_DIM = 64 };
static float sr_norm[SR_DIM], sr_w[SR_DIM * SR_DIM], sr_bias[SR_DIM], sr_embd[8 * SR_DIM];
static float *sr_norms[SR_L], *sr_biases[SR_L], *sr_none[SR_L];
static tn_i8 *sr_ws[SR_L], *sr_none_w[SR_L];
static int sr_types[SR_L], sr_etypes[SR_L], sr_ffn_dim[SR_L];
static Gemma4Weights sr_g4;
static Gemma3nWeights sr_g3n;
static Qwen4Weights sr_q4;
static float sr_sparsity[SR_L];
static void sr_model(Config *c, TransformerWeights *w, MoEConfig *mc, TransformerWeights *wm,
                     MoEConfig *moe) {
    memset(c, 0, sizeof(*c)); memset(w, 0, sizeof(*w)); memset(mc, 0, sizeof(*mc));
    c->dim = SR_DIM; c->hidden_dim = 2 * SR_DIM; c->n_layers = SR_L; c->n_heads = 4;
    c->n_kv_heads = 2; c->vocab_size = 8; c->seq_len = 64; c->rope_theta = 10000.0f;
    c->rms_norm_eps = 1e-5f; c->rope_yarn_attn_factor = 1.0f;
    for (int l = 0; l < SR_L; l++) {
        sr_norms[l] = sr_norm; sr_biases[l] = sr_bias; sr_ws[l] = (tn_i8 *)(void *)sr_w;
        sr_types[l] = WEIGHT_TYPE_F32; sr_etypes[l] = GGUF_TYPE_F16;
    }
    w->wq = w->wk = w->wv = w->wo = w->w1 = w->w2 = w->w3 = sr_ws;
    w->wq_type = w->wk_type = w->wv_type = w->wo_type = sr_types;
    w->w1_type = w->w2_type = w->w3_type = sr_types;
    w->rms_att_weight = w->rms_ffn_weight = sr_norms;
    w->rms_post_att_weight = w->rms_post_ffn_weight = w->bo = w->attn_sinks = sr_none;
    w->rms_final_weight = sr_norm;
    w->embd_f32 = sr_embd;
    *wm = *w;
    wm->has_expert_quant = true;
    wm->moe_gate_w = sr_ws;
    wm->expert_w13_quant_per_layer = wm->expert_w2_quant_per_layer = sr_etypes;
    *moe = *mc;
    moe->is_moe = true; moe->num_experts = 4; moe->num_experts_per_tok = 2;
    moe->expert_hidden_dim = 64; moe->expert_gating_func = MOE_GATING_SOFTMAX;
}

/* vk_model_supported refuses every Config and weight feature the shaders do
 * not implement (2026-12-01: Gemma 2/3 and Phi-4-mini files loaded and ran a
 * wrong forward pass). Needs no GPU and no model file: sr_model's dense and
 * MoE models are taken, then each feature alone must be refused; cases 17
 * to 24 are routing features, set on the MoE model; 25 is a ternary head;
 * 26 on are later families' features (a family that adds one adds its case
 * here). */
static void supported_refusals(void) {
    Config c0;
    TransformerWeights w0, wm;
    MoEConfig mc, moe;
    sr_model(&c0, &w0, &mc, &wm, &moe);
    const char *why = vk_model_supported(&c0, &w0, &mc);
    TEST_ASSERT(why == NULL, "vk_model_supported takes a small dense F32 model");
    why = vk_model_supported(&c0, &wm, &moe);
    TEST_ASSERT(why == NULL, "vk_model_supported takes a small routed-expert model");
    Config cy = c0;   /* YaRN (rope.comp, 2026-12-02), with its amplitude */
    cy.rope_yarn_ext_factor = 1.0f; cy.rope_freq_scale = 0.25f; cy.rope_yarn_attn_factor = 1.19f;
    TEST_ASSERT(vk_model_supported(&cy, &w0, &mc) == NULL, "vk_model_supported takes YaRN RoPE");
    Config cn = c0;   /* SmolLM3's NoPE layers (row 5-13, 2026-12-21) */
    cn.nope_step = 4;
    TEST_ASSERT(vk_model_supported(&cn, &w0, &mc) == NULL,
                "vk_model_supported takes SmolLM3's NoPE layers");
    /* Granite (row 5-13, 2026-12-21): the residual and logit scales; Granite-MoE's experts
     * add their output unscaled, so a MoE model with the residual scale stays refused. */
    Config cgr = c0;
    cgr.residual_scale = 0.22f; cgr.logit_scale = 0.25f;
    TEST_ASSERT(vk_model_supported(&cgr, &w0, &mc) == NULL,
                "vk_model_supported takes Granite's residual and logit scales");
    TEST_ASSERT(vk_model_supported(&cgr, &wm, &moe) != NULL,
                "vk_model_supported refuses Granite-MoE's residual scale");
    Config cc2 = c0;   /* Gemma 2's attention soft-cap (row 5-13, 2026-12-21) */
    cc2.attn_softcap = 50.0f;
    TEST_ASSERT(vk_model_supported(&cc2, &w0, &mc) == NULL,
                "vk_model_supported takes Gemma 2's attention soft-cap");
    /* DeepSeek-V3's routing (row 5-10, 2026-12-21): group-limited routing, a selection-only
     * bias and a leading dense layer; the bias stays refused beside the MoE split. */
    {
        MoEConfig mv = moe;
        TransformerWeights wv = wm;
        mv.n_expert_groups = 2; mv.n_group_used = 1; mv.first_k_dense_replace = 1;
        wv.moe_probs_b = sr_biases;
        why = vk_model_supported(&c0, &wv, &mv);
        char m5[200];
        snprintf(m5, sizeof(m5),
                 "vk_model_supported takes DeepSeek-V3's groups, selection bias and "
                 "a leading dense layer (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, m5);
        static const unsigned char host1[SR_L] = { 0, 1 };
        TEST_ASSERT(vk_model_supported_split(&c0, &wv, &mv, host1) != NULL,
                    "vk_model_supported refuses a selection bias beside the MoE split");
    }
    /* Row 5-09 (2026-12-09): sliding windows, partial and LongRoPE (Phi-3), attention sinks
     * and the output bias (GPT-OSS). */
    Config cs = c0;
    cs.swa_window = 4096; cs.swa_pattern = 2; cs.rope_dim = 8; cs.rope_factors_long = sr_bias;
    TransformerWeights wb = w0;
    wb.bo = wb.attn_sinks = sr_biases;
    why = vk_model_supported(&cs, &wb, &mc);
    TEST_ASSERT(why == NULL, "vk_model_supported takes sliding windows, partial RoPE, LongRoPE, "
                             "sinks and an output bias");
    cs.rope_dim = 7;
    TEST_ASSERT(vk_model_supported(&cs, &w0, &mc) != NULL,
                "vk_model_supported refuses an odd partial-rotary width");
    /* Row 5-13 (2026-12-09): GPT-OSS's routing (softmax of the picks, a router logit bias),
     * expert biases, clamped SwiGLU and MXFP4 experts; the biases not beside the MoE split. */
    {
        TransformerWeights wg = wm;
        MoEConfig mg = moe;
        Config cg = c0;
        static int mx_types[SR_L];
        for (int l = 0; l < SR_L; l++) mx_types[l] = GGUF_TYPE_MXFP4;
        mg.expert_gating_func = MOE_GATING_SOFTMAX_WEIGHT;
        wg.moe_gate_b = wg.moe_b1 = wg.moe_b2 = wg.moe_b3 = sr_biases;
        wg.expert_w13_quant_per_layer = wg.expert_w2_quant_per_layer = mx_types;
        cg.act_type = 3;
        why = vk_model_supported(&cg, &wg, &mg);
        char m2[200];
        snprintf(m2, sizeof(m2), "vk_model_supported takes GPT-OSS's routing, expert biases, "
                 "clamped SwiGLU and MXFP4 experts (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, m2);
        static const unsigned char host[SR_L] = { 1, 0 };
        TEST_ASSERT(vk_model_supported_split(&cg, &wg, &mg, host) != NULL,
                    "vk_model_supported refuses expert biases beside the MoE split");
        TEST_ASSERT(vk_model_supported(&cg, &w0, &mc) != NULL,
                    "vk_model_supported refuses the clamped SwiGLU in a dense model");
        /* A file-kept Q8_0 table (GPT-OSS's token_embd) with a Q8_0 head runs; with no head
         * the GPU can upload it does not. */
        TransformerWeights we = w0;
        we.embd_f32 = NULL; we.embd_raw = sr_embd; we.embd_raw_type = GGUF_TYPE_Q8_0;
        TEST_ASSERT(vk_model_supported(&c0, &we, &mc) != NULL,
                    "vk_model_supported refuses a file-kept table with no head it can upload");
        we.wcls_raw = sr_embd; we.wcls_raw_type = GGUF_TYPE_Q8_0;
        TEST_ASSERT(vk_model_supported(&c0, &we, &mc) == NULL,
                    "vk_model_supported takes a file-kept Q8_0 embedding with a Q8_0 head");
        /* A K-quant table (Qwen3.5-2B Q4_K_M's Q6_K token_embd) decodes rows of 256-element
         * blocks: a row is the model's width, not one 32-element block. */
        Config ck = c0;
        ck.dim = 256;
        we.embd_raw_type = GGUF_TYPE_Q6_K;
        TEST_ASSERT(vk_model_supported(&ck, &we, &mc) == NULL,
                    "vk_model_supported takes a file-kept Q6_K embedding");
    }
    /* Gemma 3 (2026-12-10): GeGLU, the embedding and query scales, both post-norms and the
     * sliding layers' own RoPE base; its soft caps (Gemma 2), a partial rotary width with
     * that base and a post-FFN norm after routed experts stay refused. */
    {
        Config cg = c0;
        TransformerWeights wg = w0;
        cg.act_type = 2; cg.embd_scale = 16.0f; cg.attn_scale = 0.0625f;
        cg.swa_window = 512; cg.swa_pattern = 6;
        wg.rms_post_att_weight = wg.rms_post_ffn_weight = sr_norms;
        wg.rope_freq_swa = sr_bias;
        why = vk_model_supported(&cg, &wg, &mc);
        char m3[200];
        snprintf(m3, sizeof(m3), "vk_model_supported takes Gemma 3's GeGLU, scales, post-norms "
                 "and sliding RoPE base (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, m3);
        Config cr = cg;
        cr.rope_dim = 8;
        TEST_ASSERT(vk_model_supported(&cr, &wg, &mc) != NULL,
                    "vk_model_supported refuses the sliding layers' base with a partial rotary");
        TransformerWeights wp = wm;
        wp.rms_post_ffn_weight = sr_norms;
        TEST_ASSERT(vk_model_supported(&c0, &wp, &moe) != NULL,
                    "vk_model_supported refuses a post-FFN norm after routed experts");
        TEST_ASSERT(vk_model_supported(&cg, &wm, &moe) != NULL,
                    "vk_model_supported refuses GeGLU in routed experts");
    }
    /* Row 5-232 (2026-12-13): a shared expert beside the routed ones, with Qwen2-MoE's
     * sigmoid gate or without one; a type the GPU does not read, a K-quant on a width that
     * is not a multiple of 256, a width past the FFN buffers stay refused. On the host's
     * layers of a split (host layer 0) layer 0's shared expert is the host's to run. */
    {
        static tn_i8 *sh_w[SR_L];
        static int sh_t[SR_L], sh_bad[SR_L] = { GGUF_TYPE_TQ1_0, GGUF_TYPE_TQ1_0 };
        static int sh_k[SR_L] = { GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K };
        for (int l = 0; l < SR_L; l++) { sh_w[l] = (tn_i8 *)(void *)sr_w; sh_t[l] = GGUF_TYPE_F16; }
        TransformerWeights ws = wm;
        MoEConfig ms = moe;
        ms.n_shared_experts = 1;
        ms.shared_expert_hidden_dim = SR_DIM;
        ws.moe_shared_w1 = ws.moe_shared_w3 = ws.moe_shared_w2 = sh_w;
        ws.shared_w1_type_per_layer = ws.shared_w3_type_per_layer = sh_t;
        ws.shared_w2_type_per_layer = sh_t;
        why = vk_model_supported(&c0, &ws, &ms);
        char m5[200];
        snprintf(m5, sizeof(m5), "vk_model_supported takes a shared expert (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, m5);
        ws.moe_shared_gate = sr_biases;
        TEST_ASSERT(vk_model_supported(&c0, &ws, &ms) == NULL,
                    "vk_model_supported takes a gated shared expert (Qwen2-MoE)");
        TransformerWeights wb2 = ws;
        wb2.shared_w2_type_per_layer = sh_bad;
        TEST_ASSERT(vk_model_supported(&c0, &wb2, &ms) != NULL,
                    "vk_model_supported refuses a shared expert type the shaders do not read");
        static const unsigned char host0[SR_L] = { 1, 1 };
        TEST_ASSERT(vk_model_supported_split(&c0, &wb2, &ms, host0) == NULL,
                    "vk_model_supported leaves a host layer's shared expert to the host");
        wb2.shared_w2_type_per_layer = sh_k;   /* Q4_K on a 64-wide input */
        TEST_ASSERT(vk_model_supported(&c0, &wb2, &ms) != NULL,
                    "vk_model_supported refuses a K-quant shared expert on a narrow width");
        MoEConfig mw = ms;
        mw.shared_expert_hidden_dim = 4 * SR_DIM;   /* past hidden_dim (hb, hb2) */
        TEST_ASSERT(vk_model_supported(&c0, &ws, &mw) != NULL,
                    "vk_model_supported refuses a shared expert wider than the FFN buffers");
    }
    /* Q5_0 and Q5_1 routed experts (row 5-239), read in their own blocks: each matrix's
     * width checked for its own type, so Q5_x down experts 32 x 3 wide run (26B-A4B's are
     * 704 = 22 x 32) where a Q4_K or Q6_K down of that width is refused. */
    {
        static int q5_0[SR_L] = { GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_0 };
        static int q5_1[SR_L] = { GGUF_TYPE_Q5_1, GGUF_TYPE_Q5_1 };
        static int q4k[SR_L] = { GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K };
        static int q6k[SR_L] = { GGUF_TYPE_Q6_K, GGUF_TYPE_Q6_K };
        Config c5 = c0;
        c5.dim = 256;
        MoEConfig m5 = moe;
        m5.expert_hidden_dim = 96;
        TransformerWeights w5 = wm;
        w5.expert_w13_quant_per_layer = q4k;
        const int *down[4] = { q5_0, q5_1, q4k, q6k };
        const char *dn[4] = { "Q5_0", "Q5_1", "Q4_K", "Q6_K" };
        for (int i = 0; i < 4; i++) {
            w5.expert_w2_quant_per_layer = (int *)down[i];
            why = vk_model_supported(&c5, &w5, &m5);
            char mq[200];
            snprintf(mq, sizeof(mq), "vk_model_supported %s Q4_K gate/up and %s down experts "
                     "96 wide (%s)", i < 2 ? "takes" : "refuses", dn[i], why ? why : "taken");
            TEST_ASSERT((why == NULL) == (i < 2), mq);
        }
        w5.expert_w13_quant_per_layer = q5_1;
        w5.expert_w2_quant_per_layer = q5_0;
        TEST_ASSERT(vk_model_supported(&c0, &w5, &moe) == NULL,
                    "vk_model_supported takes Q5_1 gate/up and Q5_0 down experts");
        /* Q5_K (Qwen3.6-35B-A3B UD's down projections, row 5-300) at 256 wide. */
        static int q5k[SR_L] = { GGUF_TYPE_Q5_K, GGUF_TYPE_Q5_K };
        m5.expert_hidden_dim = 256;
        w5.expert_w13_quant_per_layer = w5.expert_w2_quant_per_layer = q5k;
        why = vk_model_supported(&c5, &w5, &m5);
        char mk[200];
        snprintf(mk, sizeof(mk), "vk_model_supported takes Q5_K experts 256 wide (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, mk);
    }
    /* Gemma 4 31B (row 5-221): a final soft-cap, the V norm, the sliding layers' own head
     * width and the global layers' own KV head count, V from K (no attn_v) and
     * layer_output_scale; 26B-A4B's experts (row 5-243 stage 2) and E2B's and E4B's
     * per-layer embeddings, shared KV and FFN widths (stage 3). */
    {
        Config cg = c0;
        TransformerWeights wg = w0;
        MoEConfig mg = mc;
        static tn_i8 *g4_wv[SR_L];
        static const float *g4_scale[SR_L];
        static const float one = 0.5f;
        static Gemma4Weights g4;
        g4_wv[0] = sr_ws[0];   /* layer 0 sliding with attn_v, layer 1 global without */
        g4_scale[0] = g4_scale[1] = &one;
        g4.out_scale = g4_scale;
        cg.act_type = 2; cg.embd_scale = 8.0f; cg.attn_scale = 1.0f; cg.v_norm = 1;
        cg.final_softcap = 30.0f; cg.swa_window = 16; cg.swa_pattern = 2;
        cg.kv_heads_global = 1;
        mg.has_qk_norm = true; mg.attn_head_dim = 32; mg.attn_head_dim_swa = 16;
        wg.wv = g4_wv; wg.g4 = &g4;
        wg.rms_post_att_weight = wg.rms_post_ffn_weight = sr_norms;
        wg.qwen3moe_attn_q_norm = wg.qwen3moe_attn_k_norm = sr_norms;
        why = vk_model_supported(&cg, &wg, &mg);
        char m4[200];
        snprintf(m4, sizeof(m4), "vk_model_supported takes Gemma 4 31B's soft-cap, V norm, "
                 "per-layer widths and KV heads, V from K and output scale (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, m4);
        MoEConfig mw = mg;
        mw.attn_head_dim = 1024;
        TEST_ASSERT(vk_model_supported(&cg, &wg, &mw) != NULL,
                    "vk_model_supported refuses a head width above 512");
        Config cn = cg;
        cn.v_norm = 0;
        TEST_ASSERT(vk_model_supported(&cn, &wg, &mc) != NULL,
                    "vk_model_supported refuses a layer without attn_v outside wide heads");
        /* 26B-A4B (row 5-243): routed GELU experts beside the dense GeGLU branch, a
         * post-FFN norm after both, on the GPU and beside the MoE split. */
        static Gemma4Weights g4m;
        static const float *g4_rs[SR_L];
        g4m = g4;
        g4_rs[0] = g4_rs[1] = sr_norm;
        g4m.router_scale = g4m.expert_scale = g4_rs;
        g4m.pre_norm_2 = g4m.post_norm_1 = g4m.post_norm_2 = sr_norms;
        TransformerWeights wgm = wg;
        wgm.has_expert_quant = true;
        wgm.moe_gate_w = sr_ws;
        wgm.expert_w13_quant_per_layer = wgm.expert_w2_quant_per_layer = sr_etypes;
        wgm.g4 = &g4m;
        MoEConfig mgm = mg;
        mgm.is_moe = true; mgm.num_experts = 4; mgm.num_experts_per_tok = 2;
        mgm.expert_hidden_dim = 64; mgm.expert_gating_func = MOE_GATING_SOFTMAX;
        mgm.expert_weights_norm = 1;
        static const unsigned char g4host[SR_L] = { 1, 0 };
        why = vk_model_supported(&cg, &wgm, &mgm);
        snprintf(m4, sizeof(m4), "vk_model_supported takes Gemma 4 26B-A4B's experts beside the "
                 "dense FFN (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, m4);
        TEST_ASSERT(vk_model_supported_split(&cg, &wgm, &mgm, g4host) == NULL,
                    "vk_model_supported takes Gemma 4 26B-A4B beside the MoE split");
        /* E2B and E4B (stage 3): layer 1 reads layer 0's KV, its FFN is twice as wide, and
         * every layer takes a per-layer embedding (its table decoded on the host). */
        static Gemma4Weights g4e;
        static tn_i8 *g4e_w[SR_L];
        static int g4e_t[SR_L], g4e_ffn[SR_L] = { 2 * SR_DIM, 4 * SR_DIM };
        static float *g4e_n[SR_L];
        static uint16_t g4e_tok[8 * SR_L * 32];
        g4e = g4;
        for (int l = 0; l < SR_L; l++) {
            g4e_w[l] = sr_ws[l]; g4e_t[l] = WEIGHT_TYPE_F32; g4e_n[l] = sr_norm;
        }
        g4e.tok = g4e_tok; g4e.tok_type = GGUF_TYPE_F16;
        g4e.model_proj[0] = sr_ws[0]; g4e.model_proj_type[0] = WEIGHT_TYPE_F32;
        g4e.proj_norm = sr_norm;
        g4e.gate = g4e.proj = g4e_w; g4e.gate_type = g4e.proj_type = g4e_t;
        g4e.post_norm = g4e_n;
        Config ce = cg;
        ce.kv_layers = 1; ce.ple_dim = 32; ce.hidden_dim = 4 * SR_DIM;
        TransformerWeights we = wg;
        we.g4 = &g4e; we.ffn_dim = g4e_ffn;
        why = vk_model_supported(&ce, &we, &mg);
        snprintf(m4, sizeof(m4), "vk_model_supported takes E2B's shared KV, per-layer FFN "
                 "widths and per-layer embeddings (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, m4);
        Config cp = ce;
        cp.ple_dim = 24;
        TEST_ASSERT(vk_model_supported(&cp, &we, &mg) != NULL,
                    "vk_model_supported refuses a per-layer embedding width not a multiple of 32");
        TransformerWeights wf = we;
        static int g4e_odd[SR_L] = { 2 * SR_DIM, 4 * SR_DIM - 16 };
        wf.ffn_dim = g4e_odd;
        TEST_ASSERT(vk_model_supported(&ce, &wf, &mg) != NULL,
                    "vk_model_supported refuses a layer's FFN width not a multiple of 32");
    }
    TransformerWeights wt = w0;   /* BitNet: ternary projections and both sub-norms */
    static int tern_types[SR_L];
    for (int l = 0; l < SR_L; l++) tern_types[l] = WEIGHT_TYPE_TERNARY;
    wt.wq_type = wt.wk_type = wt.wv_type = wt.wo_type = tern_types;
    wt.w1_type = wt.w2_type = wt.w3_type = tern_types;
    wt.layers_are_ternary = true;
    wt.rms_attn_sub_norm = wt.rms_ffn_sub_norm = sr_norms;
    TEST_ASSERT(vk_model_supported(&c0, &wt, &mc) == NULL,
                "vk_model_supported takes ternary projections with sub-norms (BitNet)");
    static const char *const what[] = {
        "-", "-", "-", "-",   /* Gemma 2's attention soft-cap (row 5-13): part 23 */
        "-", "-", "-", "-",
        "Llama 4 NoPE layers' temperature", "Llama 4 chunked attention",
        "Llama 4 QK L2 norm", "-", "-",
        "-", "-", "-",
        "an encoder", "-", "Llama 4's gating",
        "-", "interleaved MoE layers", "routing weights before the FFN",
        "-", "-", "-", "a ternary output head",   /* DeepSeek-V3's groups and bias: row 5-10 */
        "LayerNorm (Phi-2)", "a parallel attention + FFN block", "an FFN up bias",
        "an FFN down bias", "an attention-norm bias", "a final-norm bias", "a classifier bias",
        "a gateless FFN (no w3)",
        "an FFN-norm bias (StarCoder2)",
        "-", "-",   /* Granite's residual and logit scales (row 5-13): taken above */
        "a QK-norm over all heads (OLMo 2)",
        "-",   /* a shared expert's gate (Qwen2-MoE): row 5-232, taken above */
        "-",   /* layers reading an earlier layer's KV (Gemma 4 E2B/E4B): taken above */
        "a V norm without the QK-norm",
        "per-layer embeddings without their table", "-",
        "-",   /* per-layer FFN widths (Gemma 4 E2B): taken above */
        "-",
        "an RWKV-6/RWKV-7 recurrent state",
        "Nemotron-H's Mamba-2 and latent MoE (the hybrid stack without LFM2's layers)",
        "-",
        "a layer without attn_v outside the wide-head attention",
        "AltUp streams (Gemma 3n)", "AltUp and LAuReL weights (Gemma 3n)",
        "the FFN's activation sparsity (Gemma 3n)",
        "-",
        "hyper-connections (Qwen4)",
    };
    for (size_t i = 0; i < sizeof(what) / sizeof(what[0]); i++) {
        if (what[i][0] == '-') continue;   /* runs on the GPU now (taken above) */
        Config c = c0;
        const int routed = i >= 17 && i <= 24;
        TransformerWeights w = routed ? wm : w0;
        MoEConfig m = routed ? moe : mc;
        switch (i) {
        case 0: c.act_type = 2; break;
        case 1: c.embd_scale = 8.0f; break;
        case 2: c.attn_softcap = 50.0f; break;
        case 3: c.final_softcap = 30.0f; break;
        case 4: c.attn_scale = 0.125f; break;
        case 8: c.nope_step = 4; c.attn_temp_floor = 8192; break;
        case 9: c.attn_chunk = 8192; break;
        case 10: c.qk_l2_norm = 1; break;
        case 11: w.rms_post_att_weight = sr_norms; break;
        case 12: w.rms_post_ffn_weight = sr_norms; break;
        case 16: c.is_encoder = 1; break;
        case 18: m.expert_gating_func = MOE_GATING_LLAMA4; break;
        case 19: m.n_expert_groups = 8; break;
        case 20: m.moe_layer_step = 2; break;
        case 21: m.weight_before_ffn = 1; break;
        case 22: w.moe_probs_b = sr_biases; break;
        case 25: w.wcls_is_ternary = true; break;
        case 26: c.layer_norm = 1; break;
        case 27: c.parallel_ffn = 1; break;
        case 28: w.b1 = sr_biases; break;
        case 29: w.b2 = sr_biases; break;
        case 30: w.att_norm_b = sr_biases; break;
        case 31: w.final_norm_b = sr_bias; break;
        case 32: w.wcls_b = sr_bias; break;
        case 33: w.w3 = sr_none_w; break;
        case 34: w.ffn_norm_b = sr_biases; break;
        case 35: c.residual_scale = 0.22f; break;
        case 36: c.logit_scale = 0.25f; break;
        case 37: c.qk_norm_full = 1; break;
        case 39: c.kv_layers = 1; break;
        case 40: c.v_norm = 1; break;
        case 41: c.ple_dim = 8; break;
        case 42: w.g4 = &sr_g4; break;
        case 43: w.ffn_dim = sr_ffn_dim; break;
        case 44: m.attn_head_dim_swa = 8; break;
        case 45: m.is_rwkv7 = 1; break;
        case 46: m.is_nemotron_h = 1; break;
        case 47: c.kv_heads_global = 1; break;
        case 48: w.wv = sr_none_w; break;
        case 49: c.altup_n = 4; break;
        case 50: w.g3n = &sr_g3n; break;
        case 51: w.ffn_sparsity = sr_sparsity; break;
        case 52: w.rope_freq_swa = sr_bias; break;
        case 53: w.q4 = &sr_q4; break;
        default: break;
        }
        char msg[160];
        why = vk_model_supported(&c, &w, &m);
        snprintf(msg, sizeof(msg), "vk_model_supported refuses %s (%s)", what[i],
                 why ? why : "accepted");
        TEST_ASSERT(why != NULL, msg);
    }
    /* LFM2 (row 5-271): the short convolutions run, but only from the hybrid stack's layers
     * (an LFM2 MoEConfig without them, or with a layer the mask and the stack disagree on,
     * is refused). */
    {
        MoEConfig ml = mc;
        ml.is_nemotron_h = 1;
        ml.sconv_layers = 1;
        TEST_ASSERT(vk_model_supported(&c0, &w0, &ml) != NULL,
                    "vk_model_supported refuses LFM2's mask without the hybrid stack's layers");
    }
    /* Qwen3.5's Gated DeltaNet (row 5-215): a 128-wide state runs, other state widths do
     * not; routed experts beside it (Qwen3.5-MoE, row 5-231) take moe_supported's checks. */
    static float *q35_f[SR_L];
    static int *q35_t[5] = { sr_types, sr_types, sr_types, sr_types, sr_types };
    MoEConfig q = mc;
    q.has_linear_attn = 1; q.full_attention_interval = 2; q.attn_head_dim = 16;
    q.attn_rope_dim = 8; q.ssm_conv_kernel = 4; q.ssm_group_count = 2;
    q.ssm_time_step_rank = 2; q.ssm_state_size = 128; q.ssm_inner_size = 256;
    Config cq = c0;
    cq.dim = 256;
    TransformerWeights wq = w0;
    for (int l = 0; l < SR_L; l++) q35_f[l] = sr_norm;
    memcpy(wq.q35_ssm_type, q35_t, sizeof(q35_t));
    wq.q35_ssm_conv1d = wq.q35_ssm_a = wq.q35_ssm_dt_bias = wq.q35_ssm_norm = q35_f;
    TEST_ASSERT(vk_model_supported(&cq, &wq, &q) == NULL,
                "vk_model_supported takes Qwen3.5's Gated DeltaNet");
    MoEConfig q2 = q;
    q2.ssm_state_size = 64; q2.ssm_inner_size = 128;
    TEST_ASSERT(vk_model_supported(&cq, &wq, &q2) != NULL,
                "vk_model_supported refuses a Gated DeltaNet state other than 128 wide");
    q2 = q;
    q2.is_moe = true;
    why = vk_model_supported(&cq, &wq, &q2);
    TEST_ASSERT(why && !strstr(why, "Qwen3.5"),
                "vk_model_supported takes Qwen3.5-MoE's layers to moe_supported's checks (here "
                "experts not in the stacked layout)");
}

/* vk_dev_tune (row 5-160): the measured devices' entries by PCI ID, the
 * defaults for any other device, including another of a measured vendor.
 * Needs no GPU. */
static void dev_tune_table(void) {
    TEST_ASSERT(vk_dev_tune(0x10DE, 0x1EB8).attn_rows_min == 16,
                "dev_tune: a Tesla T4 runs attn_rows from 16 rows");
    TEST_ASSERT(vk_dev_tune(0x10DE, 0x1EB8).q5k_native == 0 &&
                    vk_dev_tune(0x10DE, 0x24A0).q5k_native == 0 &&
                    vk_dev_tune(0x8086, 0x3E9B).q5k_native == 0,
                "dev_tune: no device keeps Q5_K in its own format yet (row 5-07)");
    TEST_ASSERT(vk_dev_tune(0x10DE, 0x24A0).attn_rows_min == 8,
                "dev_tune: an RTX 3070 Ti Laptop GPU runs attn_rows from 8 rows");
    TEST_ASSERT(vk_dev_tune(0x10DE, 0x2482).attn_rows_min == 4,
                "dev_tune: another NVIDIA device runs attn_rows from 4 rows");
    VkDevTune u = vk_dev_tune(0x8086, 0x3E9B);
    TEST_ASSERT(u.attn_rows_min == 4 && u.vendor == 0x8086 && u.device == 0x3E9B,
                "dev_tune: an Intel UHD 630 takes the defaults, under its own IDs");
    TEST_ASSERT(vk_dev_tune(0, 0).attn_rows_min == 4,
                "dev_tune: no device's IDs take the defaults");
    TEST_ASSERT(vk_dev_tune(0x10DE, 0x24A0).mv_rows_q8 == 56,
                "dev_tune: an RTX 3070 Ti Laptop GPU runs 8-bit steps past 56 rows on the GEMM");
    TEST_ASSERT(vk_dev_tune(0x10DE, 0x1EB8).mv_rows_q8 == 48,
                "dev_tune: a Tesla T4 runs 8-bit steps past 48 rows on the GEMM");
    TEST_ASSERT(vk_dev_tune(0x10DE, 0x2482).mv_rows_q8 == 0 && u.mv_rows_q8 == 0 &&
                    vk_dev_tune(0, 0).mv_rows_q8 == 0,
                "dev_tune: an unlisted device keeps the default 8-bit matvec bound (64)");
}

static void q8_0_conversion(void) {
    static const struct { int type; size_t bytes, per; } T[] = {
        { GGUF_TYPE_Q4_0, 18, 32 }, { GGUF_TYPE_Q5_0, 22, 32 }, { GGUF_TYPE_Q4_1, 20, 32 },
        { GGUF_TYPE_Q5_1, 24, 32 }, { GGUF_TYPE_Q5_K, 176, 256 }, { GGUF_TYPE_Q3_K, 110, 256 },
        { GGUF_TYPE_Q2_K, 84, 256 },
    };
    enum { N = 512, D = 6 };
    unsigned v = 777;
    for (size_t ti = 0; ti < sizeof T / sizeof *T; ti++) {
        size_t nblk = (size_t)D * N / T[ti].per, sb = nblk * T[ti].bytes;
        unsigned char *src = (unsigned char *)malloc(sb), *q = (unsigned char *)malloc((size_t)D * N / 32 * 34);
        float *want = (float *)malloc(sizeof(float) * D * N), *got = (float *)malloc(sizeof(float) * D * N);
        for (size_t i = 0; i < sb; i++) { v = v * 1103515245u + 12345u; src[i] = (unsigned char)(v >> 16); }
        for (size_t b = 0; b < nblk; b++) {
            /* Finite scales of either sign, subnormals among them: the
             * f16 fields at the type's offsets. */
            unsigned char *blk = src + b * T[ti].bytes;
            size_t at[2] = { 0, 2 };
            int nf = T[ti].type == GGUF_TYPE_Q4_1 || T[ti].type == GGUF_TYPE_Q5_1 ||
                     T[ti].type == GGUF_TYPE_Q5_K ? 2 : 1;
            if (T[ti].type == GGUF_TYPE_Q3_K) at[0] = 108;
            if (T[ti].type == GGUF_TYPE_Q2_K) { at[0] = 80; at[1] = 82; nf = 2; }
            for (int k = 0; k < nf; k++) {
                v = v * 1103515245u + 12345u;
                uint16_t h = (uint16_t)((v >> 16) % 0x2c00u);   /* |x| < 2^-4, subnormals included */
                if (v & 0x80000000u) h |= 0x8000u;
                memcpy(blk + at[k], &h, 2);
            }
        }
        TEST_ASSERT(src && q && want && got && vk_to_q8_0(q, src, T[ti].type, N, D) == 0, "vk_to_q8_0");
        gguf_dequant(want, src, T[ti].type, (size_t)D * N);
        gguf_dequant_q8_0(got, q, (size_t)D * N);
        int exact = T[ti].type == GGUF_TYPE_Q4_0 || T[ti].type == GGUF_TYPE_Q5_0, ok = 1;
        for (size_t b = 0; b < (size_t)D * N / 32 && ok; b++) {
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(want[b * 32 + k]));
            /* half a step, plus 127 codes times the scale's f16 rounding
             * (relative 2^-11, or 2^-25 absolute once it is subnormal) */
            float tol = exact ? 0.0f : amax / 254.0f * 1.01f + amax * 1e-3f + 127.0f * 0x1p-25f;
            for (int k = 0; k < 32; k++)
                if (fabsf(got[b * 32 + k] - want[b * 32 + k]) > tol) {
                    printf("    type %d block %zu elem %d: %.9g vs %.9g (tol %.3g)\n", T[ti].type, b, k,
                           got[b * 32 + k], want[b * 32 + k], tol);
                    ok = 0;
                    break;
                }
        }
        TEST_ASSERT(ok, exact ? "Q4_0/Q5_0 -> Q8_0 keeps every value" : "requantized to Q8_0 within half a step");
        free(src); free(q); free(want); free(got);
    }
}


/* 5-135 (review w8-place-5, F1-F3): vk_model_fixed_bytes, the count the
 * CLI sizes a Vulkan part by (DvBackendOps.part_fixed_bytes), is every byte
 * the part holds but its KV: vk_model_device_bytes (each buffer as it was
 * made) less kv_bytes_per_pos x positions. Checked at the server's 512 rows
 * with a GPU, for the whole model and its back half (its head as stored),
 * at 1024 positions (attn_rows' split-K partials) and at 16 rows. A
 * discrete device's count leaves out the logits readback (host RAM). On a
 * device with integer dots (vk8, part 7's) the count takes the 8-bit input
 * codes at every row, an upper bound: the part may quantize fewer rows at
 * a time, so there the count covers the part, within those codes' bytes.
 * 5-154: a part made with GQA attention at create (DvPartSpec.attention)
 * holds its split-K partials, and its count holds them too; the first case
 * again with GQA must count more than it by exactly those partials. 5-162:
 * a GQA part makes no attn_rows partials (only head attention runs that
 * kernel), so at 1024 positions its count is the head part's less those
 * and plus GQA's. */
static void part_count_check(VkCtx *vk, LoadedModel *M) {
    const Config *cfg = &M->config;
    const int n = cfg->n_layers, hm = vk_device_is_host_memory(vk);
    const int cases[6][4] = { { 0, 256, 512, VK_ATTN_HEAD }, { n / 2, 256, 512, VK_ATTN_HEAD },
                              { 0, 1024, 64, VK_ATTN_HEAD }, { n / 2, 256, 16, VK_ATTN_HEAD },
                              { 0, 256, 512, VK_ATTN_GQA }, { 0, 1024, 64, VK_ATTN_GQA } };
    size_t head0 = 0, head1024 = 0;
    const MoEConfig *mc = &M->moe_config;
    const int hd = (mc->has_qk_norm || mc->has_linear_attn) && mc->attn_head_dim > 0
                       ? mc->attn_head_dim : cfg->dim / cfg->n_heads;
    size_t wide = (size_t)(cfg->hidden_dim > cfg->dim ? cfg->hidden_dim : cfg->dim);
    if ((size_t)hd * (size_t)cfg->n_heads > wide) wide = (size_t)hd * (size_t)cfg->n_heads;
    for (int c = 0; c < 6; c++) {
        const int l0 = cases[c][0], seq = cases[c][1], rows = cases[c][2], attn = cases[c][3];
        char err[256] = "";
        VkModel *g = vk_model_create_split(vk, cfg, &M->weights, &M->moe_config, l0, n, 1, seq,
                                           rows, VK_KV_DEFAULT, attn, 0, NULL, err, sizeof(err));
        if (!g) {
            printf("  part %d-%d at %d rows: %s (count not checked)\n", l0, n - 1, rows, err);
            /* Gemma 4's per-layer embeddings come from the tokens: a part past layer 0
             * cannot run (the CPU's parts refuse it too, cpu_backend.c). */
            if (cfg->ple_dim > 0 && l0 > 0)
                TEST_ASSERT(strstr(err, "per-layer embeddings") != NULL,
                            "a Gemma 4 part past layer 0 is refused for its per-layer embeddings");
            continue;
        }
        TEST_ASSERT(cfg->ple_dim == 0 || l0 == 0,
                    "no Gemma 4 part with per-layer embeddings starts past layer 0");
        const size_t kv = vk_model_kv_bytes_per_pos(cfg, &M->moe_config, l0, n, VK_KV_DEFAULT) *
                          (size_t)seq;
        const size_t held = vk_model_device_bytes(g) - kv;
        const size_t readback = hm ? 0 : (size_t)rows * (size_t)cfg->vocab_size * 4;
        const size_t count = vk_model_fixed_bytes(vk, cfg, &M->weights, &M->moe_config, l0, n,
                                                  1, seq, rows, attn, NULL, hm) + readback;
        printf("  part %d-%d, %d positions, %d rows%s: holds %.4f GB besides its KV, counted "
               "%.4f GB\n", l0, n - 1, seq, rows, attn == VK_ATTN_GQA ? ", GQA" : "",
               (double)held / 1e9, (double)count / 1e9);
        if (c == 0) head0 = count;
        if (c == 2) head1024 = count;
        if (attn == VK_ATTN_GQA && vk_model_attention(g) == VK_ATTN_GQA) {
            const size_t nq = (size_t)cfg->n_heads;
            const size_t part = (size_t)rows * nq * 32 * (size_t)(hd + 2) * 4;
            const size_t rows_part = hd == 64 || hd == 128
                                         ? (size_t)rows * nq * 16 * (size_t)(hd + 2) * 4 : 0;
            if (seq < 1024)
                TEST_ASSERT(head0 > 0 && count == head0 + part,
                            "a GQA part's count is the head part's and its split-K partials");
            else
                TEST_ASSERT(head1024 > 0 && count == head1024 - rows_part + part,
                            "a GQA part at 1024 positions has GQA's partials, not attn_rows'");
        }
        if (!vk_has_idot(vk)) {
            TEST_ASSERT_EQ(count, held, "vk_model_fixed_bytes is the part's bytes besides its KV");
        } else {
            const size_t codes = (size_t)rows * (wide + wide / 32 * 8);
            TEST_ASSERT(count >= held && count - held <= codes,
                        "vk_model_fixed_bytes covers the part, within the 8-bit codes' bytes");
        }
        vk_model_free(g);
    }
}

/* Q5_K's device form (row 5-07): vk_q5k_native(vk) is read once per context, and a forced
 * native that the context cannot run (DAVROS_VK_IDOT=0: no 8-bit kernels) takes the Q8_0 copy,
 * so that part's logits are bit for bit the forced copy's (DAVROS_VK_Q5K=q8). With the 8-bit
 * kernels a forced native must be what the context answers (asserted first, so the rest
 * cannot pass on the copy), its count must hold (part_count_check) and its logits stay within
 * part 7's 8-bit bound of the CPU on the Q5_K weights dequantized (q5k_ref_weights), the
 * weights both forms stand for. The copy's distance from that reference prints beside it:
 * the copy rounds the weights a second time, so native should be no farther. Only for
 * models with Q5_K projections. */
static int has_q5k(const LoadedModel *M) {
    const TransformerWeights *w = &M->weights;
    for (int l = 0; l < M->config.n_layers; l++)
        if (w->wq_type[l] == WEIGHT_TYPE_Q5K || w->wk_type[l] == WEIGHT_TYPE_Q5K ||
            w->wv_type[l] == WEIGHT_TYPE_Q5K || w->wo_type[l] == WEIGHT_TYPE_Q5K ||
            w->w1_type[l] == WEIGHT_TYPE_Q5K || w->w2_type[l] == WEIGHT_TYPE_Q5K ||
            w->w3_type[l] == WEIGHT_TYPE_Q5K)
            return 1;
    return 0;
}

/* One context opened with DAVROS_VK_IDOT=idot and DAVROS_VK_Q5K=q5 (env strings), its
 * vk_q5k_native answer in *native, and the logits of one 8-row prompt step of toks into out;
 * 0 on success. Also checks that the part reports that same form for its Q5_K projections
 * (vk_model_q5k_form, row 5-165: what a server's [GPU] line says), whatever the answer. */
static int q5k_form_run(LoadedModel *M, const int *toks, const char *idot, const char *q5,
                        int *native, VkCtx **keep, float *out) {
    const char *dv = getenv("DAVROS_VK_DEVICE");
    char err[256] = "";
    setenv("DAVROS_VK_IDOT", idot, 1);
    setenv("DAVROS_VK_Q5K", q5, 1);
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    unsetenv("DAVROS_VK_Q5K");
    setenv("DAVROS_VK_IDOT", "0", 1);
    if (!vk) return -1;
    *native = vk_q5k_native(vk);
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 1, 16, 8, err,
                                 sizeof(err));
    int ps[8], sl[8], rc = -1;
    unsigned char wt[8];
    for (int i = 0; i < 8; i++) { ps[i] = i; sl[i] = 0; wt[i] = 1; }
    if (g) rc = vk_model_forward(g, toks, ps, sl, wt, 8, out);
    int own = -1;
    const int n5 = vk_model_q5k_form(g, &own);
    TEST_ASSERT(!g || (n5 > 0 && own == *native),
                "Q5_K forms: the part reports its Q5_K projections in the form the context took");
    vk_model_free(g);
    if (keep) *keep = vk;
    else vk_close(vk);
    return rc;
}

/* cpu_weights' reference in *D, with each Q5_K projection dequantized to F32 instead of
 * its Q8_0 copy: what cpu_weights holds when the device keeps Q5_K native (ref_q5k).
 * D gets pointer and type arrays of its own; q5k_ref_free frees them and the F32 copies. */
static void q5k_ref_weights(LoadedModel *M, TransformerWeights *D) {
    const TransformerWeights *w = &M->weights;
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    const int L = c->n_layers, dim = c->dim, hid = c->hidden_dim;
    const int hd = mc->has_qk_norm && mc->attn_head_dim > 0 ? mc->attn_head_dim
                                                            : dim / c->n_heads;
    const int qd = hd * c->n_heads, kvd = hd * c->n_kv_heads;
    const int ns[7] = { dim, dim, dim, qd, dim, hid, dim };
    const int ds[7] = { qd, kvd, kvd, dim, hid, dim, hid };
    tn_i8 **const src[7] = { w->wq, w->wk, w->wv, w->wo, w->w1, w->w2, w->w3 };
    const int *const st[7] = { w->wq_type, w->wk_type, w->wv_type, w->wo_type, w->w1_type,
                               w->w2_type, w->w3_type };
    *D = *cpu_weights(M);
    tn_i8 ***fs[7] = { &D->wq, &D->wk, &D->wv, &D->wo, &D->w1, &D->w2, &D->w3 };
    int **ts[7] = { &D->wq_type, &D->wk_type, &D->wv_type, &D->wo_type, &D->w1_type,
                    &D->w2_type, &D->w3_type };
    for (int i = 0; i < (mc->is_moe ? 4 : 7); i++) {
        tn_i8 **f = (tn_i8 **)malloc((size_t)L * sizeof(tn_i8 *));
        int *t = (int *)malloc((size_t)L * sizeof(int));
        memcpy(f, *fs[i], (size_t)L * sizeof(tn_i8 *));
        memcpy(t, *ts[i], (size_t)L * sizeof(int));
        for (int l = 0; l < L; l++) {
            if (st[i][l] != WEIGHT_TYPE_Q5K) continue;
            const size_t e = (size_t)ns[i] * ds[i];
            float *x = (float *)malloc(e * sizeof(float));
            gguf_dequant_q5_k(x, src[i][l], e);
            f[l] = (tn_i8 *)x;
            t[l] = WEIGHT_TYPE_F32;
        }
        *fs[i] = f;
        *ts[i] = t;
    }
}

static void q5k_ref_free(LoadedModel *M, TransformerWeights *D) {
    const TransformerWeights *w = &M->weights;
    tn_i8 **const fs[7] = { D->wq, D->wk, D->wv, D->wo, D->w1, D->w2, D->w3 };
    int *const ts[7] = { D->wq_type, D->wk_type, D->wv_type, D->wo_type, D->w1_type,
                         D->w2_type, D->w3_type };
    const int *const st[7] = { w->wq_type, w->wk_type, w->wv_type, w->wo_type, w->w1_type,
                               w->w2_type, w->w3_type };
    for (int i = 0; i < (M->moe_config.is_moe ? 4 : 7); i++) {
        for (int l = 0; l < M->config.n_layers; l++)
            if (st[i][l] == WEIGHT_TYPE_Q5K) free(fs[i][l]);
        free(fs[i]);
        free(ts[i]);
    }
}

/* The prompt-shape probe (kq_shape_probe, row 5-166) times each K-quant type on the part's
 * first projection of that type in q, k, v, o, gate, down, up order: in llama.cpp's Q4_K_M
 * and Q4_K_S, Q5_K and Q6_K sit only in v and down, which a probe over q and gate alone never
 * found. A part of 512-row steps (past mv_rows_q8, where the prompt matmul runs) on a context
 * with the 8-bit kernels and Q5_K native forced; skipped where the device probes nothing. */
static int first_proj(const LoadedModel *M, int type) {
    const TransformerWeights *w = &M->weights;
    for (int l = 0; l < M->config.n_layers; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                           w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        /* Experts: not probed (Gemma 4's dense branch beside them is). */
        const int np = M->moe_config.is_moe && !(w->g4 && w->g4->router_scale) ? 4 : 7;
        for (int i = 0; i < np; i++)
            if (t[i] == type || (type == WEIGHT_TYPE_Q4K && t[i] == WEIGHT_TYPE_Q4K_X8))
                return l * 7 + i;
    }
    return -1;
}

static void part_kq_probe(LoadedModel *M) {
    const char *dv = getenv("DAVROS_VK_DEVICE");
    char err[256] = "";
    /* Native forced, so the Q5_K probe runs wherever the device can keep Q5_K (no device does by
     * default yet); vk_q5k_native says whether this one took it. */
    setenv("DAVROS_VK_IDOT", "1", 1);
    setenv("DAVROS_VK_Q5K", "native", 1);
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    unsetenv("DAVROS_VK_Q5K");
    setenv("DAVROS_VK_IDOT", "0", 1);
    VkModel *g = vk && vk_has_idot(vk) && vk_has_coopmat_s8(vk)
                     ? vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 1, 512, 512,
                                       err, sizeof(err))
                     : NULL;
    const int p4 = vk_model_kq_probed(g, 0), p5 = vk_model_kq_probed(g, 1);
    if (!g || (p4 < 0 && p5 < 0)) {
        printf("  (no prompt-shape probe on this device or model) kq probe skipped\n");
    } else {
        const int want4 = first_proj(M, WEIGHT_TYPE_Q4K);
        const int want5 = vk_q5k_native(vk) ? first_proj(M, WEIGHT_TYPE_Q5K) : -1;
        printf("  prompt-shape probe: Q4_K on %d (want %d), Q5_K on %d (want %d)\n", p4, want4,
               p5, want5);
        TEST_ASSERT(p4 == want4, "kq probe: Q4_K timed on the part's first Q4_K projection");
        TEST_ASSERT(p5 == want5, "kq probe: native Q5_K timed on the first Q5_K projection");
    }
    vk_model_free(g);
    if (vk) vk_close(vk);
}

static void part_q5k_forms(LoadedModel *M, ThreadPool *tp, const int *toks) {
    if (!has_q5k(M)) {
        printf("  (no Q5_K projections) Q5_K device forms skipped\n");
        return;
    }
    const int V = M->config.vocab_size;
    float *cp = (float *)malloc((size_t)8 * V * sizeof(float));
    float *fb = (float *)malloc((size_t)8 * V * sizeof(float));
    float *nt = (float *)malloc((size_t)8 * V * sizeof(float));
    float *c8 = (float *)malloc((size_t)8 * V * sizeof(float));
    int n_cp = -1, n_fb = -1, n_nt = -1, n_c8 = -1;
    VkCtx *v8 = NULL;
    TEST_ASSERT(cp && fb && nt && c8, "Q5_K forms: buffers");
    if (cp && fb && nt && c8) {
        int r0 = q5k_form_run(M, toks, "0", "q8", &n_cp, NULL, cp);
        int r1 = q5k_form_run(M, toks, "0", "native", &n_fb, NULL, fb);
        TEST_ASSERT(r0 == 0 && r1 == 0 && n_cp == 0 && n_fb == 0,
                    "Q5_K forms: native forced without the 8-bit kernels takes the Q8_0 copy");
        TEST_ASSERT(r0 == 0 && r1 == 0 && memcmp(cp, fb, (size_t)8 * V * sizeof(float)) == 0,
                    "Q5_K forms: that fallback's logits are the copy's bits");
        int r2 = q5k_form_run(M, toks, "1", "native", &n_nt, &v8, nt);
        /* A device with the 8-bit kernels must honour the forced native (NVIDIA's do). */
        const int can = v8 && vk_has_idot(v8) && vk_has_coopmat_s8(v8);
        TEST_ASSERT(!can || n_nt == 1, "Q5_K forms: native forced with the 8-bit kernels is taken");
        if (can && n_nt == 1) {
            /* Both forms against the CPU on the Q5_K weights dequantized, the weights both
             * stand for, on the test's prompt: part 7's bound is for real text. On ids 1 +
             * 97 i, junk as text, a T4 read native 1.06e-2 (two rows 2-4e-2) and the copy
             * 8.2e-3; on the prompt 1.1e-3 and 2.0e-3. */
            int r3 = q5k_form_run(M, toks, "1", "q8", &n_c8, NULL, c8);
            TEST_ASSERT(r2 == 0 && r3 == 0 && n_c8 == 0, "Q5_K forms: native and copy parts run");
            TransformerWeights D;
            q5k_ref_weights(M, &D);
            double kl = 0, kl_c8 = 0;
            M->state->current_pos = 0;
            for (int p = 0; r2 == 0 && r3 == 0 && p < 8; p++) {
                const float *ref = transformer_forward(toks[p], p, &M->config, &D, M->state,
                                                       &M->moe_config, tp);
                kl += kl_div(ref, nt + (size_t)p * V, V) / 8;
                kl_c8 += kl_div(ref, c8 + (size_t)p * V, V) / 8;
            }
            q5k_ref_free(M, &D);
            printf("  Q5_K forms: against the CPU on Q5_K dequantized, 8 rows on the 8-bit "
                   "kernels: native mean KL %.2e, Q8_0 copy %.2e\n", kl, kl_c8);
            TEST_ASSERT(r2 == 0 && r3 == 0 && kl < 1e-2,
                        "Q5_K forms: native logits within part 7's bound of the CPU's");
            if (v8) part_count_check(v8, M);
        } else {
            printf("  (no 8-bit kernels on this device) Q5_K native form skipped\n");
        }
    }
    if (v8) vk_close(v8);
    free(cp); free(fb); free(nt); free(c8);
}


#endif

#if defined(DAVROS_HAS_VULKAN)
/* Part 16 (row 5-141, 2026-12-06): a GQA part's split-K must not depend on
 * its context, which --placement auto fits to the device's free memory: two
 * parts of one model at 4096 and 8192 positions (what two starts with
 * different free memory fit) run the same 300 tokens in 32-row steps under
 * GQA attention, and position 299's logits must have the same bits. */
static void part16_gqa_ctx(VkCtx *vk, LoadedModel *M) {
    const int V = M->config.vocab_size, seqs[2] = { 4096, 8192 };
    float *out[2] = { (float *)malloc((size_t)V * sizeof(float)),
                      (float *)malloc((size_t)V * sizeof(float)) };
    int ran = 0;
    for (int k = 0; k < 2 && out[0] && out[1]; k++) {
        char err[256] = "";
        VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 1, seqs[k], 32,
                                     err, sizeof(err));
        if (!g || vk_model_set_attention(g, VK_ATTN_GQA) != 0) {
            printf("  (GQA at %d positions: %s) skipped\n", seqs[k], g ? "no GQA kernel" : err);
            vk_model_free(g);
            break;
        }
        int tk[32], ps[32], sl[32], ok = 1;
        unsigned char wt[32];
        for (int p0 = 0; p0 < 300 && ok; p0 += 32) {
            int n = 300 - p0 < 32 ? 300 - p0 : 32;
            memset(wt, 0, sizeof(wt));
            wt[n - 1] = 1;
            for (int i = 0; i < n; i++) { tk[i] = 100 + (p0 + i) % 500; ps[i] = p0 + i; sl[i] = 0; }
            ok = vk_model_forward(g, tk, ps, sl, wt, n, out[k]) == 0;
        }
        TEST_ASSERT(ok, "GQA steps at a fitted context");
        vk_model_free(g);
        ran += ok;
    }
    if (ran == 2) {
        int same = memcmp(out[0], out[1], (size_t)V * sizeof(float)) == 0;
        printf("  GQA split-K, position 299, parts of 4096 and 8192 positions: %s\n",
               same ? "same bits" : "bits differ");
        TEST_ASSERT(same, "GQA attention's bits do not depend on the part's context");
    }
    free(out[0]); free(out[1]);
}

/* Part 23 (row 3-13): a model made with its KV in blocks the host names (kv_blocks, the
 * tables out of id order and slot 1's blocks between slot 0's) against the fixed table:
 * the same rows (a 40-row prompt chunk of slot 0 crossing three blocks beside slot 1's
 * first row, then two-row decode steps) give the same logits, bit for bit, with each
 * attention kernel. */
static void part23_paged(VkCtx *vk, LoadedModel *M) {
    static const int T0[8] = { 9, 2, 14, 5, 11, 0, 7, 3 }, T1[8] = { 4, 12, 1, 15, 6, 10, 13, 8 };
    const int *const tbl1[2] = { T0, T1 };
    const int V = M->config.vocab_size, R = 48;
    float *out[2] = { (float *)malloc((size_t)2 * V * sizeof(float)),
                      (float *)malloc((size_t)2 * V * sizeof(float)) };
    for (int kind = VK_ATTN_HEAD; kind <= VK_ATTN_GQA && out[0] && out[1]; kind++) {
        VkModel *g[2] = { NULL, NULL };
        char err[256] = "";
        for (int k = 0; k < 2; k++)
            g[k] = vk_model_create_split(vk, &M->config, &M->weights, &M->moe_config, 0,
                                         M->config.n_layers, 2, 128, R, VK_KV_DEFAULT, kind,
                                         k ? 16 : 0, NULL, err, sizeof(err));
        if (!g[0] || !g[1]) {
            printf("  (paged KV, attention %d: %s) skipped\n", kind, err);
            vk_model_free(g[0]);
            vk_model_free(g[1]);
            continue;
        }
        TEST_ASSERT(vk_model_kv_blocks(g[0]) == 0 && vk_model_kv_blocks(g[1]) == 16,
                    "paged KV: the model reports its blocks");
        int same = 1, finite = 1;
        int ok = vk_model_test_kv_fill(g[0]) == 0 && vk_model_test_kv_fill(g[1]) == 0;
        /* The fill is seen: a row at position 3 of a sequence no step wrote reads positions
         * 0 to 2 of its block as they are. (Slot 1's rows below write those again before a row
         * reads them.) */
        {
            int tk3 = 5, ps3 = 3, sl3 = 1;
            unsigned char w3 = 1;
            const int *tb3[1] = { T1 };
            vk_model_set_tables(g[1], tb3);
            TEST_ASSERT(ok && vk_model_forward(g[1], &tk3, &ps3, &sl3, &w3, 1, out[1]) == 0 &&
                            !isfinite(out[1][0]),
                        "paged KV: a row that reads positions no step wrote gives NaN");
        }
        for (int s = 0; s < 9 && ok; s++) {
            int tk[48], ps[48], sl[48], n = 0;
            unsigned char wt[48];
            const int *tb[48];
            if (s == 0) {   /* slot 0's prompt, then slot 1's first token */
                for (int i = 0; i < 40; i++, n++) { tk[n] = 100 + i; ps[n] = i; sl[n] = 0; }
                tk[n] = 7; ps[n] = 0; sl[n] = 1; n++;
            } else {
                tk[0] = 200 + s; ps[0] = 39 + s; sl[0] = 0;
                tk[1] = 300 + s; ps[1] = s; sl[1] = 1; n = 2;
            }
            for (int i = 0; i < n; i++) {
                wt[i] = (unsigned char)(s > 0 || i >= 39);
                tb[i] = tbl1[sl[i]];
            }
            for (int k = 0; k < 2 && ok; k++) {
                vk_model_set_tables(g[k], k ? tb : NULL);
                ok = vk_model_forward(g[k], tk, ps, sl, wt, n, out[k]) == 0;
            }
            if (ok) same &= memcmp(out[0], out[1], (size_t)2 * V * sizeof(float)) == 0;
            /* The pools began as NaN: a row that read a position no step wrote shows. */
            for (size_t i = 0; ok && i < (size_t)2 * V; i++)
                finite &= isfinite(out[0][i]) && isfinite(out[1][i]);
        }
        TEST_ASSERT(ok, "paged KV: both models ran");
        TEST_ASSERT(finite, "paged KV: every logit finite on pools that began as NaN (no row "
                            "read a position that was not written)");
        printf("  paged KV, attention %s: %s\n", kind ? "gqa" : "head",
               same ? "same bits" : "differ");
        TEST_ASSERT(same, "paged KV: logits bit-identical to the fixed table");
        /* A recurrent model's row also reads its slot's own state, so another slot's row
         * on the same table is not the same row there: the two checks below need a model
         * whose state is its KV. */
        if (moe_is_recurrent(&M->moe_config)) {
            printf("  (a recurrent state is the slot's, not the table's) shared-table checks "
                   "skipped\n");
            vk_model_free(g[0]);
            vk_model_free(g[1]);
            continue;
        }
        /* The blocks are the table's, not the slot's: slot 1's row with slot 0's table (a
         * shared prefix) gives slot 0's next logits. */
        int tk1 = 999, ps1 = 48, s0 = 0, s1 = 1;
        unsigned char w1 = 1;
        const int *tb0[1] = { T0 };
        ok = ok && vk_model_forward(g[0], &tk1, &ps1, &s0, &w1, 1, out[0]) == 0;
        vk_model_set_tables(g[1], tb0);
        ok = ok && vk_model_forward(g[1], &tk1, &ps1, &s1, &w1, 1, out[1]) == 0;
        TEST_ASSERT(ok && memcmp(out[0], out[1], (size_t)V * sizeof(float)) == 0,
                    "paged KV: a row reads its table's blocks, whatever its slot");
        /* Copy-on-write (vk_model_kv_block_copy): positions 32-35 of slot 0's block T0[2]
         * copied into block T1[1] (never written), then a row at position 36 on the table
         * { T0[0], T0[1], T1[1] } reads them from the copy: the logits of slot 0's own row at
         * 36, bit for bit. */
        const int cw[3] = { T0[0], T0[1], T1[1] };
        const int *tbc[1] = { cw };
        int tk36 = 136, ps36 = 36;
        TEST_ASSERT(vk_model_kv_block_copy(g[1], T0[2], T0[2], 4) != 0 &&
                        vk_model_kv_block_copy(g[1], T0[2], T1[1], 17) != 0 &&
                        vk_model_kv_block_copy(g[0], T0[2], T1[1], 4) != 0,
                    "paged KV: a copy onto itself, of a block's worth plus one, or unpaged fails");
        ok = ok && vk_model_kv_block_copy(g[1], T0[2], T1[1], 4) == 0;
        ok = ok && vk_model_forward(g[0], &tk36, &ps36, &s0, &w1, 1, out[0]) == 0;
        vk_model_set_tables(g[1], tbc);
        ok = ok && vk_model_forward(g[1], &tk36, &ps36, &s1, &w1, 1, out[1]) == 0;
        TEST_ASSERT(ok && memcmp(out[0], out[1], (size_t)V * sizeof(float)) == 0,
                    "paged KV: a block's first rows copied, a row after them reads the copy");
        vk_model_free(g[0]);
        vk_model_free(g[1]);
    }
    free(out[0]);
    free(out[1]);
}

/* A context on the test's device opened with the advisory and hard buffer limits lowered
 * (DAVROS_VK_MAX_BUFFER and DAVROS_VK_MAX_BUFFER_HARD, read at vk_open; a NULL leaves one
 * as the device's), or NULL. */
static VkCtx *open_limited(const char *adv, const char *hard, char *err, size_t err_cap) {
    const char *dv = getenv("DAVROS_VK_DEVICE");
    if (adv) setenv("DAVROS_VK_MAX_BUFFER", adv, 1);
    if (hard) setenv("DAVROS_VK_MAX_BUFFER_HARD", hard, 1);
    VkCtx *c = vk_open(dv ? atoi(dv) : -1, err, err_cap);
    unsetenv("DAVROS_VK_MAX_BUFFER");
    unsetenv("DAVROS_VK_MAX_BUFFER_HARD");
    return c;
}

/* Part 23b (row 5-283): the KV in several buffers, one model made on a context whose
 * advisory limit (DAVROS_VK_MAX_BUFFER) holds 4 KV blocks, so its 16 blocks lie in 4
 * buffers and part 23's tables cross them in every step; then one whose limit holds 1 block
 * (16 buffers, the shaders' split constant 1: a buffer is then a block). Against a model
 * whose KV is one buffer, on part 23's steps: the same logits bit for bit with each
 * attention kernel and with 8-bit KV, a copy-on-write from a block of one buffer into a
 * block of another read back as the source, and kv_read of a slot whose blocks span the
 * buffers equal to the one-buffer model's (the host reads each block from its own buffer, so
 * shaders that wrote it anywhere else fail here whatever the logits say). Then a limit below
 * one block refuses the part, naming the limit; a buffer past the hard limit
 * (DAVROS_VK_MAX_BUFFER_HARD) refuses it, naming that; and a buffer past only the advisory
 * limit is made, as the driver allows. */
static void part23b_kv_split(LoadedModel *M) {
    static const int T0[8] = { 9, 2, 14, 5, 11, 0, 7, 3 }, T1[8] = { 4, 12, 1, 15, 6, 10, 13, 8 };
    const int *const tbl1[2] = { T0, T1 };
    const char *dv = getenv("DAVROS_VK_DEVICE");
    const int V = M->config.vocab_size, R = 48;
    char err[256] = "";
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    if (!vk) { printf("  (no Vulkan device: %s) KV split skipped\n", err); return; }
    /* The caller's DAVROS_VK_KV=f32 would override each kind asked for here (kv_kind). */
    unsetenv("DAVROS_VK_KV");
    static const int kinds[2] = { VK_KV_DEFAULT, VK_KV_Q8 };
    for (int ki = 0; ki < 4; ki++) {
        const int kvt = kinds[ki % 2], per = ki < 2 ? 4 : 1, nbuf = 16 / per;
        /* A K block's bytes: half a position's K and V (all of it with MLA, whose one row is
         * K alone), for DV_KV_BLOCK positions (the 8-bit cache's scales are in their own,
         * smaller buffers). */
        const size_t blk = vk_model_kv_bytes_per_pos(&M->config, &M->moe_config, 0,
                                                     M->config.n_layers, kvt) /
                           (M->moe_config.has_mla ? 1 : 2) * DV_KV_BLOCK;
        char lim[32];
        snprintf(lim, sizeof(lim), "%zu", (size_t)per * blk + blk / 2);
        VkCtx *vl = open_limited(lim, NULL, err, sizeof(err));
        TEST_ASSERT(vl != NULL, "KV split: a context with the advisory limit lowered");
        for (int kind = VK_ATTN_HEAD; vl && kind <= VK_ATTN_GQA; kind++) {
            VkModel *g[2];
            g[0] = vk_model_create_split(vk, &M->config, &M->weights, &M->moe_config, 0,
                                         M->config.n_layers, 2, 128, R, kvt, kind, 16, NULL,
                                         err, sizeof(err));
            g[1] = vk_model_create_split(vl, &M->config, &M->weights, &M->moe_config, 0,
                                         M->config.n_layers, 2, 128, R, kvt, kind, 16, NULL,
                                         err, sizeof(err));
            if (!g[0] || !g[1]) {
                printf("  (KV split, kv %d, attention %d: %s) skipped\n", kvt, kind, err);
                vk_model_free(g[0]);
                vk_model_free(g[1]);
                continue;
            }
            TEST_ASSERT(vk_model_kv_buffers(g[0]) == 1 && vk_model_kv_buffers(g[1]) == nbuf,
                        per == 4 ? "KV split: 16 blocks at 4 a buffer take 4 buffers, unlimited 1"
                                 : "KV split: 16 blocks at 1 a buffer take 16 buffers");
            TEST_ASSERT(vk_model_kv_split(g[0]) == 0 && vk_model_kv_split(g[1]) > 0,
                        "KV split: the split model's pipelines take the split, the other's not");
            float *out[2] = { (float *)malloc((size_t)2 * V * sizeof(float)),
                              (float *)malloc((size_t)2 * V * sizeof(float)) };
            int same = 1, ok = out[0] && out[1];
            for (int s = 0; s < 9 && ok; s++) {
                int tk[48], ps[48], sl[48], n = 0;
                unsigned char wt[48];
                const int *tb[48];
                if (s == 0) {
                    for (int i = 0; i < 40; i++, n++) { tk[n] = 100 + i; ps[n] = i; sl[n] = 0; }
                    tk[n] = 7; ps[n] = 0; sl[n] = 1; n++;
                } else {
                    tk[0] = 200 + s; ps[0] = 39 + s; sl[0] = 0;
                    tk[1] = 300 + s; ps[1] = s; sl[1] = 1; n = 2;
                }
                for (int i = 0; i < n; i++) {
                    wt[i] = (unsigned char)(s > 0 || i >= 39);
                    tb[i] = tbl1[sl[i]];
                }
                for (int k = 0; k < 2 && ok; k++) {
                    vk_model_set_tables(g[k], tb);
                    ok = vk_model_forward(g[k], tk, ps, sl, wt, n, out[k]) == 0;
                }
                if (ok) same &= memcmp(out[0], out[1], (size_t)2 * V * sizeof(float)) == 0;
            }
            TEST_ASSERT(ok, "KV split: both models ran");
            printf("  KV in %d buffers, kv %s, attention %s: %s\n", vk_model_kv_buffers(g[1]),
                   kvt == VK_KV_Q8 ? "8-bit" : "f16", kind ? "gqa" : "head",
                   same ? "same bits" : "differ");
            TEST_ASSERT(same, "KV split: logits bit-identical to the KV in one buffer");
            /* Part 23's copy-on-write with the copy in another buffer: positions 32-35 of
             * block T0[2] (14: buffer 3, or 14 at one block a buffer) into block T1[0] (4:
             * buffer 1, or 4), then a row at 36
             * reads them through the table { T0[0], T0[1], T1[0] }. */
            const int cw[3] = { T0[0], T0[1], T1[0] };
            const int *tbc[1] = { cw };
            int tk36 = 136, ps36 = 36, s0 = 0;
            unsigned char w1 = 1;
            for (int k = 0; k < 2 && ok; k++) {
                ok = vk_model_kv_block_copy(g[k], T0[2], T1[0], 4) == 0;
                vk_model_set_tables(g[k], tbc);
                ok = ok && vk_model_forward(g[k], &tk36, &ps36, &s0, &w1, 1, out[k]) == 0;
            }
            TEST_ASSERT(ok && memcmp(out[0], out[1], (size_t)V * sizeof(float)) == 0,
                        "KV split: a block copied across buffers reads as the one-buffer copy");
            free(out[0]);
            free(out[1]);
            vk_model_free(g[0]);
            vk_model_free(g[1]);
        }
        if (!M->moe_config.has_linear_attn && !M->moe_config.has_mla &&
            !M->moe_config.sconv_layers) {
            /* kv_read and kv_write (vk_runs_io's runs over several buffers): a fixed-table
             * model of 2 slots x 128 positions has the same 16 blocks, slot 1's 40-position
             * prompt in blocks 8-10 (buffer 2, or buffers 8-10 at one block a buffer). Its
             * read must equal the one-buffer model's; written into slot 0 (buffers 0 and 1,
             * or 0-2) it must read back the same. Not for a part that refuses the
             * per-position export (part 19). */
            VkModel *f[2];
            for (int k = 0; k < 2; k++) {
                f[k] = vk_model_create_split(k ? vl : vk, &M->config, &M->weights,
                                             &M->moe_config, 0,
                                             M->config.n_layers, 2, 128, R, kvt, VK_ATTN_HEAD,
                                             0, NULL, err, sizeof(err));
            }
            int type = 0;
            size_t bpp = 0;
            int ok = f[0] && f[1] && vk_model_kv_buffers(f[1]) == nbuf &&
                     vk_model_kv_info(f[0], &type, &bpp) == 0;
            unsigned char *rd[3] = { NULL, NULL, NULL };
            float *lo = (float *)malloc((size_t)V * sizeof(float));
            for (int i = 0; ok && i < 3; i++)
                ok = (rd[i] = (unsigned char *)malloc(40 * bpp)) != NULL;
            int tk[40], ps[40], sl[40];
            unsigned char wt[40];
            for (int i = 0; i < 40; i++) {
                tk[i] = 100 + i; ps[i] = i; sl[i] = 1; wt[i] = (unsigned char)(i == 39);
            }
            for (int k = 0; ok && k < 2; k++)
                ok = lo && vk_model_forward(f[k], tk, ps, sl, wt, 40, lo) == 0 &&
                     vk_model_kv_read(f[k], 1, 0, 40, rd[k]) == 0;
            ok = ok && vk_model_kv_write(f[1], 0, 0, 40, rd[1]) == 0 &&
                 vk_model_kv_read(f[1], 0, 0, 40, rd[2]) == 0;
            TEST_ASSERT(ok && memcmp(rd[0], rd[1], 40 * bpp) == 0 &&
                            memcmp(rd[1], rd[2], 40 * bpp) == 0,
                        "KV split: kv_read and kv_write over the buffers as over one");
            for (int i = 0; i < 3; i++) free(rd[i]);
            free(lo);
            vk_model_free(f[0]);
            vk_model_free(f[1]);
        }
        if (vl) vk_close(vl);
        if (per != 4) continue;   /* the refusal once a kind */
        /* Below one block: nothing fits, and the refusal names the limit. */
        snprintf(lim, sizeof(lim), "%zu", blk / 2);
        VkCtx *vn = open_limited(lim, NULL, err, sizeof(err));
        err[0] = '\0';
        VkModel *gn = vn ? vk_model_create_split(vn, &M->config, &M->weights, &M->moe_config, 0,
                                                 M->config.n_layers, 2, 128, R, kvt,
                                                 VK_ATTN_HEAD, 16, NULL, err, sizeof(err))
                         : NULL;
        printf("  KV block past the limit: %s\n", gn ? "made" : err);
        TEST_ASSERT(vn && !gn && strstr(err, "DAVROS_VK_MAX_BUFFER") != NULL,
                    "KV split: a block past the largest buffer refuses the part, naming it");
        vk_model_free(gn);
        if (vn) vk_close(vn);
    }
    /* A buffer that is not KV (the logits readback, rows x vocab floats) between the two limits:
     * the part is made, as the driver allows, and gives the unlimited part's logits bit for bit;
     * past the hard limit the part is refused, naming it. Limits set just under and over that
     * buffer, on a part of enough rows that the readback is the largest buffer it and its
     * context make: past the context's 64 MiB staging buffer (vk_open fails under it) and, on
     * a model whose classifier or experts are larger, skipped. */
    {
        const int Rb = (int)((((size_t)160 << 20) + (size_t)V * 4 - 1) / ((size_t)V * 4));
        const size_t rb = (size_t)Rb * (size_t)V * 4;
        const size_t wcls = (size_t)M->config.dim * (size_t)V * 4;   /* at most F32 */
        if (wcls >= rb || M->moe_config.num_experts > 0) {
            printf("  (a classifier of %.0f MB or routed experts: other buffers may pass the "
                   "readback's limit) advisory-limit check skipped\n", (double)wcls / 1e6);
            setenv("DAVROS_VK_KV", "f32", 1);
            vk_close(vk);
            return;
        }
        char adv[32], hard[32];
        snprintf(adv, sizeof(adv), "%zu", rb - 4096);
        snprintf(hard, sizeof(hard), "%zu", rb + 4096);
        VkCtx *va = open_limited(adv, hard, err, sizeof(err));
        if (!va) printf("  (a context with the limits lowered: %s)\n", err);
        VkModel *g[2] = { NULL, NULL };
        g[0] = vk_model_create_split(vk, &M->config, &M->weights, &M->moe_config, 0,
                                     M->config.n_layers, 1, 128, Rb, VK_KV_DEFAULT, VK_ATTN_HEAD,
                                     0, NULL, err, sizeof(err));
        err[0] = '\0';
        g[1] = va ? vk_model_create_split(va, &M->config, &M->weights, &M->moe_config, 0,
                                          M->config.n_layers, 1, 128, Rb, VK_KV_DEFAULT,
                                          VK_ATTN_HEAD, 0, NULL, err, sizeof(err))
                  : NULL;
        printf("  a %zu-byte logits readback past the advisory limit, under the hard one: %s\n", rb,
               g[1] ? "made" : err);
        TEST_ASSERT(g[0] && g[1], "a buffer past only the advisory limit is asked for and made");
        float *out[2] = { (float *)malloc((size_t)V * sizeof(float)),
                          (float *)malloc((size_t)V * sizeof(float)) };
        int ok = g[0] && g[1] && out[0] && out[1];
        int tk[8], ps[8], sl[8];
        unsigned char wt[8];
        for (int i = 0; i < 8; i++) { tk[i] = 100 + i; ps[i] = i; sl[i] = 0; wt[i] = i == 7; }
        for (int k = 0; ok && k < 2; k++)
            ok = vk_model_forward(g[k], tk, ps, sl, wt, 8, out[k]) == 0;
        TEST_ASSERT(ok && memcmp(out[0], out[1], (size_t)V * sizeof(float)) == 0,
                    "that part's logits are the unlimited part's, bit for bit");
        free(out[0]);
        free(out[1]);
        vk_model_free(g[0]);
        vk_model_free(g[1]);
        if (va) vk_close(va);
        snprintf(hard, sizeof(hard), "%zu", rb - 4096);
        VkCtx *vh = open_limited(NULL, hard, err, sizeof(err));
        if (!vh) printf("  (a context with the hard limit lowered: %s)\n", err);
        err[0] = '\0';
        VkModel *gh = vh ? vk_model_create_split(vh, &M->config, &M->weights, &M->moe_config, 0,
                                                 M->config.n_layers, 1, 128, Rb, VK_KV_DEFAULT,
                                                 VK_ATTN_HEAD, 0, NULL, err, sizeof(err))
                         : NULL;
        printf("  the same readback past the hard limit: %s\n", gh ? "made" : err);
        char gib[32];
        snprintf(gib, sizeof(gib), "%.2f GiB", (double)rb / 1073741824.0);
        TEST_ASSERT(vh && !gh && strstr(err, "DAVROS_VK_MAX_BUFFER_HARD") != NULL &&
                        strstr(err, "largest buffer") != NULL && strstr(err, gib) != NULL,
                    "a buffer past the hard limit refuses the part, naming the limit and size");
        vk_model_free(gh);
        if (vh) vk_close(vh);
    }
    setenv("DAVROS_VK_KV", "f32", 1);
    vk_close(vk);
}

/* Part 23c (row 5-274): a model with its sliding-window layers' KV in blocks of their own
 * (vk_model_create_swa) against the one-kind paged model, with each attention kernel, over
 * the test model with a window of SW_WIN on every other layer. Two sequences run SW_POS
 * positions each, as prompt chunks of 16 and 12 rows beside the other's rows, then one-row
 * steps. The sliding tables follow the host's rule (batch_core's swa_trim): after a step a
 * sequence gives back its sliding blocks wholly below its next row + 1 - window -
 * DV_SWA_MARGIN, and a block given back is the next one either sequence takes; its entry
 * is then SW_POISON, an id far past the cache. The logits are bit-identical in every step,
 * and the model reports both kinds and takes no block copy. */
#define SW_WIN 24
#define SW_POS 224
#define SW_FULL 256           /* full blocks of either model: more than the run takes */
#define SW_SLIDE 20           /* sliding blocks: more than two windows and a step need */
#define SW_POISON (1 << 28)
static void part23c_paged_swa(VkCtx *vk, LoadedModel *M) {
    const int V = M->config.vocab_size, win = M->config.swa_window, pat = M->config.swa_pattern;
    const int L = M->config.n_layers;
    if (M->moe_config.has_linear_attn || M->moe_config.has_mla) {
        printf("  (Qwen3.5's and MLA's models keep one kind of block) sliding blocks skipped\n");
        return;
    }
    M->config.swa_window = SW_WIN;
    /* Gemma 4's pattern sets each layer's head width and KV heads: it keeps its own. */
    if (M->moe_config.attn_head_dim_swa <= 0 && M->config.kv_heads_global <= 0)
        M->config.swa_pattern = 2;
    float *out[2] = { (float *)malloc((size_t)32 * V * sizeof(float)),
                      (float *)malloc((size_t)32 * V * sizeof(float)) };
    /* The third leg (head attention) makes the two-kind model on a context whose advisory
     * limit holds one block of the larger kind but not two (row 5-283's split at shift 0):
     * every KV array then takes a buffer a block, which the pipelines must know. */
    char err[256] = "", lim[32];
    /* A K block of the larger kind, in the caller's KV type (DAVROS_VK_KV, which the
     * models' kv_kind follows). */
    const char *kt = getenv("DAVROS_VK_KV");
    const int kv = kt && strcmp(kt, "f32") == 0 ? VK_KV_F32 : VK_KV_DEFAULT;
    const size_t pp = vk_model_kv_bytes_per_pos(&M->config, &M->moe_config, 0, L, kv);
    const size_t ps = vk_model_kv_bytes_per_pos_swa(&M->config, &M->moe_config, 0, L, kv);
    const size_t big = (pp - ps > ps ? pp - ps : ps) / 2 * DV_KV_BLOCK;
    snprintf(lim, sizeof(lim), "%zu", big + big / 2);
    VkCtx *vl = open_limited(lim, NULL, err, sizeof(err));
    for (int leg = 0; leg < 3 && out[0] && out[1]; leg++) {
        const int kind = leg == 1 ? VK_ATTN_GQA : VK_ATTN_HEAD, kb[2] = { SW_FULL, SW_SLIDE };
        VkCtx *vt = leg == 2 ? vl : vk;
        if (!vt) continue;
        VkModel *one = vk_model_create_split(vk, &M->config, &M->weights, &M->moe_config, 0, L,
                                             2, SW_POS, 32, VK_KV_DEFAULT, kind, SW_FULL, NULL,
                                             err, sizeof(err));
        VkModel *two = one ? vk_model_create_swa(vt, &M->config, &M->weights, &M->moe_config, 0,
                                                 L, 2, SW_POS, 32, VK_KV_DEFAULT, kind, kb, NULL,
                                                 err, sizeof(err))
                           : NULL;
        if (!one || !two) {
            printf("  (sliding blocks, attention %d: %s) skipped\n", kind, err);
            vk_model_free(one);
            vk_model_free(two);
            continue;
        }
        TEST_ASSERT(vk_model_kv_blocks_swa(one) == 0 && vk_model_kv_blocks_swa(two) == SW_SLIDE &&
                        vk_model_kv_blocks(two) == SW_FULL,
                    "sliding blocks: the model reports both kinds");
        if (leg < 2)
            TEST_ASSERT(vk_model_device_bytes(two) < vk_model_device_bytes(one),
                        "sliding blocks: the model holds less than one kind of as many blocks");
        else
            TEST_ASSERT(vk_model_kv_buffers(two) > 1 && vk_model_kv_buffers_swa(two) > 1 &&
                            vk_model_kv_split(two) > 0,
                        "sliding blocks: several KV buffers, and the pipelines take the split");
        int full[2][SW_POS / 16], sw[2][SW_POS / 16], fl[SW_SLIDE], nf = 0;
        int held[2] = { 0, 0 }, lo[2] = { 0, 0 }, at[2] = { 0, 0 };
        for (int i = SW_SLIDE - 1; i >= 0; i--) fl[nf++] = i;
        for (int s = 0; s < 2; s++)
            for (int i = 0; i < SW_POS / 16; i++) full[s][i] = 2 * i + s;
        int same = 1, ok = 1, steps = 0, given = 0;
        while (ok && (at[0] < SW_POS || at[1] < SW_POS)) {
            int tk[32], ps[32], sl[32], n = 0;
            unsigned char wt[32];
            const int *tf[32], *ts[32];
            for (int s = 0; s < 2; s++) {
                const int k = at[s] >= SW_POS ? 0 : at[s] < 192 ? 16 - 4 * s : 1;
                for (int j = 0; j < k; j++, n++) {
                    const int p = at[s] + j;
                    tk[n] = 100 + (13 * p + 7 * s) % 400; ps[n] = p; sl[n] = s;
                    wt[n] = (unsigned char)(j == k - 1);
                    tf[n] = full[s];
                    ts[n] = sw[s];
                }
                /* The sliding blocks of the rows this step writes. */
                while (k > 0 && held[s] * 16 < at[s] + k && nf > 0) sw[s][held[s]++] = fl[--nf];
                ok &= held[s] * 16 >= at[s] + k;
                at[s] += k;
            }
            for (int k = 0; k < 2 && ok; k++) {
                vk_model_set_tables(k ? two : one, tf);
                if (k) vk_model_set_tables_swa(two, ts);
                ok = vk_model_forward(k ? two : one, tk, ps, sl, wt, n, out[k]) == 0;
            }
            int nw = 0;
            for (int i = 0; i < n; i++) nw += wt[i];
            if (ok) same &= memcmp(out[0], out[1], (size_t)nw * V * sizeof(float)) == 0;
            steps++;
            /* After the step: give back what every coming row's window has left behind. */
            for (int s = 0; s < 2; s++) {
                const int keep = (at[s] + 1 - SW_WIN - DV_SWA_MARGIN) / 16;
                for (; lo[s] < keep && lo[s] < held[s]; lo[s]++, given++) {
                    fl[nf++] = sw[s][lo[s]];
                    sw[s][lo[s]] = SW_POISON;
                }
            }
        }
        printf("  sliding blocks, attention %s%s: %d steps, %d sliding blocks given back, %d "
               "taken from %d, %s\n", kind ? "gqa" : "head", leg == 2 ? ", a buffer a block" : "",
               steps, given, held[0] + held[1], SW_SLIDE, same ? "same bits" : "differ");
        TEST_ASSERT(ok, "sliding blocks: both models ran every step");
        TEST_ASSERT(given > 0 && held[0] + held[1] > SW_SLIDE,
                    "sliding blocks: blocks given back were taken again");
        TEST_ASSERT(same, "sliding blocks: logits bit-identical to the one-kind model");
        TEST_ASSERT(vk_model_kv_block_copy(two, 0, 1, 4) != 0,
                    "sliding blocks: a model with two kinds takes no block copy");
        vk_model_free(one);
        vk_model_free(two);
    }
    free(out[0]);
    free(out[1]);
    if (vl) vk_close(vl);
    M->config.swa_window = win;
    M->config.swa_pattern = pat;
}

/* Part 18 (2026-12-10, row 5-205): a prompt step of R rows (every row wanting logits, two
 * slots) run in one submit, then with a submit budget of one multiply-add, so record_step
 * cuts it at every layer half and classifier pass (vk_model_set_submit_budget), twice: every
 * logit of both cut steps must have the uncut step's bits, and the cut step must have run as
 * more submits (vk_busy's count). */
/* Part 20 (row 5-215): a recurrent model's per-slot state (Qwen3.5's Gated
 * DeltaNet: q35_conv.comp's history, q35_delta.comp's state). Four slots run
 * interleaved: slot 0 a prompt in chunks of 5 rows (each chunk's state
 * carried to the next), slots 1-3 one-row decode steps beside it in the same
 * steps; then slot 2 starts a new sequence at position 0 on its dirty state.
 * Each slot's last logits must equal its tokens run alone on the CPU. A
 * state not reset at position 0, a conv history one row off, or a state
 * shared across slots fails one of them. */
static void part20_recurrent_slots(VkCtx *vk, LoadedModel *M, ThreadPool *tp) {
    enum { S = 4, P = 23, C = 5 };
    if (!M->moe_config.has_linear_attn && !M->moe_config.sconv_layers) return;
    char err[256] = "";
    const int V = M->config.vocab_size;
    /* Every step holds up to 8 rows. With cooperative matrices past 4 rows they would run on
     * f16 inputs, which a recurrent state carries forward (slot 1 of the tiny qwen4exp Q8_0:
     * 7.2e-2 from the CPU, 2.5e-6 on the matvec): this part checks each slot's state, so
     * its steps keep to the matvec and the f32 bound. */
    const char *old = getenv("DAVROS_VK_MV_ROWS");
    char keep[32] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_VK_MV_ROWS", "8", 1);
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, S, 64, 16, err,
                                 sizeof(err));
    /* vk_model_create reads the variable into a static whenever it is set, so a later
     * model needs it back as it was, or at the default (4) when it was unset. */
    setenv("DAVROS_VK_MV_ROWS", old ? keep : "4", 1);
    TEST_ASSERT(g != NULL, "upload the model (recurrent slots)");
    float *gl = (float *)malloc((size_t)16 * V * sizeof(float));
    float *last = (float *)malloc((size_t)S * V * sizeof(float));
    int tok[S][P];
    for (int s = 0; s < S; s++)
        for (int p = 0; p < P; p++) tok[s][p] = 1 + (37 * p + 101 * s + 7) % 9000;
    int ok = g && gl && last;
    /* Step k: slot 0's rows [5k, 5k + 5) (a prompt chunk), then one row of
     * each other slot at position k. */
    int at0 = 0;
    for (int k = 0; ok && at0 < P; k++) {
        int tk[16], ps[16], sl[16], n = 0;
        unsigned char wt[16];
        const int c = P - at0 < C ? P - at0 : C;
        for (int i = 0; i < c; i++, n++) {
            tk[n] = tok[0][at0 + i]; ps[n] = at0 + i; sl[n] = 0; wt[n] = at0 + i == P - 1;
        }
        for (int s = 1; s < S; s++, n++) { tk[n] = tok[s][k]; ps[n] = k; sl[n] = s; wt[n] = 1; }
        ok = vk_model_forward(g, tk, ps, sl, wt, n, gl) == 0;
        int o = 0;
        for (int r = 0; r < n; r++) {
            if (!wt[r]) continue;
            memcpy(last + (size_t)sl[r] * V, gl + (size_t)o * V, (size_t)V * sizeof(float));
            o++;
        }
        at0 += c;
    }
    /* Slot 2 starts over with slot 3's tokens: its old state must not leak. */
    const int k2 = (P + C - 1) / C;
    for (int p = 0; ok && p < k2; p++) {
        int s2 = 2;
        unsigned char w1 = 1;
        ok = vk_model_forward(g, &tok[3][p], &p, &s2, &w1, 1, last + (size_t)2 * V) == 0;
    }
    TEST_ASSERT(ok, "gpu steps (recurrent slots)");
    /* The CPU, each slot's tokens alone from position 0. */
    const int len[S] = { P, k2, k2, k2 };
    const int src[S] = { 0, 1, 3, 3 };
    double worst = 0;
    int same = 1;
    for (int s = 0; ok && s < S; s++) {
        const float *cl = NULL;
        for (int p = 0; p < len[s]; p++)
            cl = transformer_forward(tok[src[s]][p], p, &M->config, cpu_weights(M), M->state,
                                     &M->moe_config, tp);
        const double e = rel_l2(last + (size_t)s * V, cl, V);
        if (e > worst) worst = e;
        same &= argmax(last + (size_t)s * V, V) == argmax(cl, V);
    }
    printf("  recurrent slots: 4 slots interleaved, a 5-row chunked prompt, a reused slot: "
           "worst relative L2 %.2e vs the CPU, argmax %s\n", worst, same ? "same" : "differs");
    TEST_ASSERT(ok && worst < 1e-3 && same,
                "each slot's state is its own: interleaved, chunked and reused slots match the "
                "CPU");
    free(gl);
    free(last);
    vk_model_free(g);
}

/* Part 22 (row 5-231): Qwen4's sparse attention past the indexer's budget, as test_cu_model's
 * part 22 (a model whose top_k is small, e.g. the tiny qwen4exp made with top_k 32: sparse
 * from position 35). P tokens in 7-row steps, then 4 one-row steps, slot 1, every row wanting
 * logits; each step's last row's logits against the CPU fed the same tokens, and the last
 * step's picks: top_k cells and the tail, ascending and visible. A pick is discrete, so a
 * near tie on the tiny model's random weights can move a row more than the dense rows' bound:
 * the sparse rows get the 8-bit KV's bound (part 13's 5e-2). */
static void part22_qsa_sparse(VkCtx *vk, LoadedModel *M, ThreadPool *tp) {
    enum { P = 90, C = 7 };
    const MoEConfig *mc = &M->moe_config;
    if (!M->weights.q4 || mc->qsa_ratio <= 0 ||
        (mc->qsa_top_k / mc->qsa_ratio + 1) * mc->qsa_ratio > P - 10) {
        printf("  (no indexer whose budget a %d-token prompt passes) part 22 skipped\n", P);
        return;
    }
    char err[256] = "";
    const int V = M->config.vocab_size;
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, mc, 2, 128, 16, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (sparse attention)");
    if (!g) { printf("  %s\n", err); return; }
    float *gl = (float *)malloc((size_t)C * V * sizeof(float));
    int tok[P + 4];
    for (int p = 0; p < P + 4; p++) tok[p] = 1 + (53 * p + 11) % 9000;
    double worst = 0, dense = 0;
    int ok = gl != NULL, same = 1;
    M->state->current_pos = 0;
    const float *cl = NULL;
    const int from = (mc->qsa_top_k / mc->qsa_ratio + 1) * mc->qsa_ratio;
    for (int p0 = 0; ok && p0 < P + 4;) {
        const int c = p0 < P ? (P - p0 < C ? P - p0 : C) : 1;
        int ps[C], sl[C];
        unsigned char wt[C];
        for (int i = 0; i < c; i++) { ps[i] = p0 + i; sl[i] = 1; wt[i] = 1; }
        ok = vk_model_forward(g, &tok[p0], ps, sl, wt, c, gl) == 0;
        for (int i = 0; ok && i < c; i++)
            cl = transformer_forward(tok[p0 + i], p0 + i, &M->config, cpu_weights(M), M->state,
                                     &M->moe_config, tp);
        const float *gr = gl + (size_t)(c - 1) * V;
        const double e = ok ? rel_l2(gr, cl, V) : 1.0;
        if (p0 + c - 1 >= from) {
            if (e > worst) worst = e;
            same &= argmax(gr, V) == argmax(cl, V);
        } else if (e > dense) {
            dense = e;
        }
        p0 += c;
    }
    int sel[1 << 12], nsel[1] = { 0 }, stride = 0, order = 1;
    ok = ok && vk_model_qsa_sel(g, 1, sel, nsel, &stride) == 0 &&
         stride <= (int)(sizeof(sel) / sizeof(*sel));
    const int pos = P + 3, tail = (pos + 1) % mc->qsa_ratio;
    for (int i = 1; ok && i < nsel[0]; i++) order &= sel[i] > sel[i - 1] && sel[i] <= pos;
    printf("  sparse attention past the budget (top_k %d, ratio %d, positions to %d): worst "
           "relative L2 %.2e vs the CPU (below the budget %.2e), argmax %s; the last row picked "
           "%d cells\n", mc->qsa_top_k, mc->qsa_ratio, pos, worst, dense,
           same ? "same" : "differs", nsel[0]);
    TEST_ASSERT(ok, "gpu steps (sparse attention)");
    TEST_ASSERT(nsel[0] == mc->qsa_top_k + tail && order,
                "the last row picks top_k cells and its tail, ascending and visible");
    TEST_ASSERT(worst < 5e-2 && same, "sparse attention matches the CPU past the budget");
    free(gl);
    vk_model_free(g);
}

/* Part 21 (row 5-215): a recurrent model's draft undo (vk_model_seq_arm, seq_settle). Slot 0
 * reads a P-token prompt, then one step runs its decode row and D draft rows; settle keeps
 * `keep` of them. The next step (one more token, on slot 0) must give the logits slot 1 gives
 * after reading the same prompt and then, in one step, the decode token and the kept drafts:
 * the undo leaves the state of the rows kept, the conv history included. keep D settles
 * nothing (every draft kept). Bit for bit where 1 to D + 1 rows run the same kernels. Qwen4
 * runs P 12 and D 8: its n-gram conv ring (10 rows) and token ring (8) by position take the
 * rejected drafts' entries over the ones the next rows read, which the undo must put back.
 * Last, a settle that must replay a step that took no snapshot fails (-1). */
static void part21_draft_undo(VkCtx *vk, LoadedModel *M) {
    const int q4 = M->weights.q4 != NULL, P = q4 ? 12 : 6, D = q4 ? 8 : 3;
    if (!M->moe_config.has_linear_attn) return;
    char err[256] = "";
    const int V = M->config.vocab_size;
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 2, 64, 16, err,
                                 sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (draft undo)");
    float *a = (float *)malloc((size_t)16 * V * sizeof(float));
    float *b = (float *)malloc((size_t)16 * V * sizeof(float));
    int ok = g && a && b, tok[12 + 8 + 2];
    for (int i = 0; i < P + D + 2; i++) tok[i] = 3 + (57 * i + 11) % 7000;
    double worst = 0;
    for (int keep = 0; ok && keep <= D; keep = keep < 2 ? keep + 1 : keep < D ? D : D + 1) {
        int ps[16], sl[16];
        unsigned char wt[16];
        /* Slot 0: the prompt, then its decode row and D drafts in one step, armed. */
        for (int i = 0; i < P; i++) { ps[i] = i; sl[i] = 0; wt[i] = i == P - 1; }
        ok = vk_model_forward(g, tok, ps, sl, wt, P, a) == 0;
        ok = ok && vk_model_seq_arm(g, 0, P + 1, D) == 0;
        for (int i = 0; i <= D; i++) { ps[i] = P + i; sl[i] = 0; wt[i] = 1; }
        ok = ok && vk_model_forward(g, tok + P, ps, sl, wt, 1 + D, a) == 0;
        ok = ok && vk_model_seq_settle(g, 0, keep) == 0;
        /* The row after the kept ones, on slot 0 ... */
        int t = tok[P + 1 + keep] ^ 1, p = P + 1 + keep, s0 = 0, s1 = 1;
        unsigned char w1 = 1;
        ok = ok && vk_model_forward(g, &t, &p, &s0, &w1, 1, a) == 0;
        /* ... and on slot 1, in the same step shapes: the prompt, then the decode token and
         * the kept drafts in one step, without drafts armed. */
        for (int i = 0; i < P; i++) { ps[i] = i; sl[i] = 1; wt[i] = i == P - 1; }
        ok = ok && vk_model_forward(g, tok, ps, sl, wt, P, b) == 0;
        for (int i = 0; i <= keep; i++) { ps[i] = P + i; sl[i] = 1; wt[i] = 1; }
        ok = ok && vk_model_forward(g, tok + P, ps, sl, wt, 1 + keep, b) == 0;
        ok = ok && vk_model_forward(g, &t, &p, &s1, &w1, 1, b) == 0;
        const double e = ok ? rel_l2(a, b, V) : 1.0;
        if (e > worst) worst = e;
        printf("  draft undo: %d drafts, %d kept: next step relative L2 %.2e vs a slot fed only "
               "the kept rows\n", D, keep, e);
    }
    const int same = vk_model_same_kernel_rows(g, 1) >= 1 + D;
    TEST_ASSERT(ok && (same ? worst == 0.0 : worst < 1e-3),
                "draft undo: the state after settle is the kept rows' (each keep)");
    /* Slot 0 armed with drafts its next step does not hold (the step runs one row elsewhere):
     * no snapshot, so a settle that keeps fewer must refuse rather than replay. */
    int t0 = tok[0], p0 = 0, s0 = 0;
    unsigned char w0 = 1;
    int fail_ok = g && vk_model_seq_arm(g, 0, P + 1, D) == 0 &&
                  vk_model_forward(g, &t0, &p0, &s0, &w0, 1, a) == 0 &&
                  vk_model_seq_settle(g, 0, 0) == -1;
    TEST_ASSERT(fail_ok, "draft undo: settling a slot its step took no snapshot of fails");
    free(a);
    free(b);
    vk_model_free(g);
}

/* Part 23 (rows 3-113, 5-265): a draft's hidden rows (vk_model_set_taps, end_taps). One
 * step of R rows of a prompt with taps of the inputs of layers 1 and n_layers - 1 and the
 * final-normed hidden (DV_TAP_NORM_OUT; Qwen4: its hc streams, DV_TAP_HC_OUT) gives, row by
 * row, the CPU batched forward's taps of the same rows (forward_taps; the normed hidden
 * through row_hidden), within the GPU's tolerance; with the taps set again to none a step
 * keeps none; a tap outside the part is refused. */
static void part23_taps(VkCtx *vk, LoadedModel *M, ThreadPool *tp) {
    enum { R = 6 };
    const Config *c = &M->config;
    const int q4 = M->weights.q4 != NULL, nl = c->n_layers, dim = c->dim;
    if (nl < 3) return;
    const int wide = q4 ? M->weights.q4->hc * dim : dim;
    /* The CPU runs the hybrid stack (LFM2) as one unit, with no taps to compare. */
    if (M->weights.nemo) {
        printf("  (the CPU's hybrid stack has no taps) taps skipped\n");
        return;
    }
    char err[256] = "";
    VkModel *g = vk_model_create(vk, c, &M->weights, &M->moe_config, 1, 64, R, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (taps)");
    if (!g) return;
    const int bad = nl;
    TEST_ASSERT(vk_model_set_taps(g, &bad, 1) == -1, "taps: a layer past the part is refused");
    const int tap[3] = { 1, nl - 1, q4 ? DV_TAP_HC_OUT : DV_TAP_NORM_OUT };
    TEST_ASSERT(vk_model_set_taps(g, tap, 3) == 0, "taps: two layer inputs and the head's");
    int tok[R], ps[R], sl[R];
    unsigned char wt[R];
    for (int i = 0; i < R; i++) {
        tok[i] = 5 + (31 * i + 7) % 900; ps[i] = i; sl[i] = 0; wt[i] = 1;
    }
    float *gl = (float *)malloc((size_t)R * c->vocab_size * sizeof(float));
    const size_t tw = (size_t)2 * dim + (size_t)wide;
    float *gt = (float *)malloc((size_t)R * tw * sizeof(float));
    float *ct = (float *)malloc((size_t)R * tw * sizeof(float));
    float *cl = (float *)malloc((size_t)R * c->vocab_size * sizeof(float));
    int ok = gl && gt && ct && cl && vk_model_forward(g, tok, ps, sl, wt, R, gl) == 0;
    const float *t = ok ? vk_model_end_taps(g) : NULL;
    ok = ok && t != NULL;
    if (ok) memcpy(gt, t, (size_t)R * tw * sizeof(float));
    /* The CPU: the same rows through the batched forward, its taps and normed hidden
     * (Qwen4: its streams, hc_res_out). */
    RunState s;
    SpecBatchScratch sb;
    memset(&s, 0, sizeof(s));
    memset(&sb, 0, sizeof(sb));
    ok = ok && run_state_alloc_model(&s, c, &M->moe_config, 64) == TN_OK &&
         spec_batch_scratch_alloc(&sb, c, R) == TN_OK;
    if (ok) {
        sw_init(&s.sw, 64, 0);
        RunState *st[R];
        for (int i = 0; i < R; i++) st[i] = &s;
        const int layers[2] = { 1, nl - 1 };
        float *tl = (float *)malloc((size_t)R * 2 * dim * sizeof(float));
        unsigned char all[R];
        memset(all, 1, sizeof(all));
        sb.tap_layer = layers;
        sb.n_taps = 2;
        sb.tap_out = tl;
        float *ho = (float *)malloc((size_t)R * wide * sizeof(float));
        if (q4) sb.hc_res_out = ho;
        else { sb.row_hidden = all; sb.hidden_out = ho; }
        ok = tl && ho && transformer_forward_multi_ex(tok, ps, st, R, wt, c, cpu_weights(M), &sb,
                                                      &M->moe_config, tp, cl) == TN_OK;
        sb.tap_out = NULL; sb.row_hidden = NULL; sb.hidden_out = NULL; sb.hc_res_out = NULL;
        for (int i = 0; ok && i < R; i++) {
            memcpy(ct + (size_t)i * tw, tl + (size_t)i * 2 * dim, (size_t)2 * dim * sizeof(float));
            memcpy(ct + (size_t)i * tw + 2 * dim, ho + (size_t)i * wide,
                   (size_t)wide * sizeof(float));
        }
        free(tl);
        free(ho);
    }
    double worst = 0;
    for (int i = 0; ok && i < R; i++) {
        for (int j = 0; j < 3; j++) {
            const size_t at = (size_t)i * tw + (size_t)j * dim;
            const size_t w = j < 2 ? (size_t)dim : (size_t)wide;
            const double e = rel_l2(gt + at, ct + at, (int)w);
            if (e > worst) worst = e;
        }
    }
    printf("  taps: %d rows, layers 1 and %d and the %s: worst relative L2 %.2e vs the CPU\n", R,
           nl - 1, q4 ? "hc streams" : "normed hidden", worst);
    TEST_ASSERT(ok && worst < 2e-2, "taps: each row's hidden rows are the CPU's");
    ok = vk_model_set_taps(g, NULL, 0) == 0 && vk_model_forward(g, tok, ps, sl, wt, 1, gl) == 0;
    TEST_ASSERT(ok && vk_model_end_taps(g) == NULL, "taps: none set, none kept");
    run_state_free_model(&s, c, &M->moe_config);
    spec_batch_scratch_free(&sb);
    free(gl); free(gt); free(ct); free(cl);
    vk_model_free(g);
}

static void part18_submit_cuts(VkCtx *vk, LoadedModel *M) {
    const int V = M->config.vocab_size;
    char err[256] = "";
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 2, 256, 256, err,
                                 sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (256 rows)");
    if (!g) { printf("  %s\n", err); return; }
    enum { R = 256 };
    int *tk = (int *)malloc(R * sizeof(int)), *ps = (int *)malloc(R * sizeof(int));
    int *sl = (int *)malloc(R * sizeof(int));
    unsigned char *wt = (unsigned char *)malloc(R);
    float *a = (float *)malloc((size_t)R * V * sizeof(float));
    float *b = (float *)malloc((size_t)R * V * sizeof(float));
    for (int i = 0; tk && ps && sl && wt && i < R; i++) {
        tk[i] = 3 + (i * 29) % 900; ps[i] = i % (R / 2); sl[i] = i / (R / 2); wt[i] = 1;
    }
    unsigned long long b0, s0, b1, s1, b2, s2;
    vk_model_set_submit_budget(g, 0);
    vk_busy(vk, &b0, &s0);
    int ok = a && b && tk && ps && sl && wt && vk_model_forward(g, tk, ps, sl, wt, R, a) == 0;
    vk_busy(vk, &b1, &s1);
    /* One multiply-add: every unit past the first opens its own submit. Twice: a cut step
     * recurs (a replay of the cache would run only its last recording). */
    vk_model_set_submit_budget(g, 1);
    ok = ok && vk_model_forward(g, tk, ps, sl, wt, R, b) == 0;
    vk_busy(vk, &b2, &s2);
    int again = ok && memcmp(a, b, (size_t)R * V * sizeof(float)) == 0;
    ok = ok && vk_model_forward(g, tk, ps, sl, wt, R, b) == 0;
    again = again && ok && memcmp(a, b, (size_t)R * V * sizeof(float)) == 0;
    TEST_ASSERT(ok, "256-row steps, uncut and cut");
    if (ok) {
        int same = again;
        printf("  submit cuts, %d rows: %llu submit(s) uncut, %llu cut; logits %s\n", R,
               s1 - s0, s2 - s1, same ? "the same bits" : "differ");
        if (s1 - s0 == 0)
            printf("  (submit count: no timestamps on this queue, vk_busy counts none) skipped\n");
        else
            TEST_ASSERT(s2 - s1 > s1 - s0 + 1,
                        "a step past the submit budget runs as several submits");
        TEST_ASSERT(same, "a step cut into submits has the uncut step's logits, bit for bit");
    }
    free(tk); free(ps); free(sl); free(wt); free(a); free(b);
    vk_model_free(g);
}

/* Part 23 (row 5-93): LoRA adapters and steering on a part. Two seeded rank-8 adapters on
 * all seven targets (f16 values, as a .lora.bin holds) and a seeded control vector; slot 0
 * runs adapter a, slot 1 adapter b and steering, slot 2 nothing. One 3-row decode step after
 * each slot's own 8-row prompt step: each row's logits against the CPU's run of the same
 * sequence with the same extras (the part 10 bound), and the plain row bit for bit against
 * the same steps on a part that never had extras. A part whose steps do not apply them is
 * caught by the CPU comparison, a row given another row's adapter too. */
static void lora_fill(LoRAModule *mo, int rank, int n, int d, unsigned *seed) {
    float *A = (float *)malloc((size_t)rank * n * sizeof(float));
    float *B = (float *)malloc((size_t)d * rank * sizeof(float));
    for (size_t i = 0; A && i < (size_t)rank * n; i++) {
        *seed = *seed * 1664525u + 1013904223u;
        A[i] = round_f16(((float)(*seed >> 8) / 16777216.0f - 0.5f) * 0.12f);
    }
    for (size_t i = 0; B && i < (size_t)d * rank; i++) {
        *seed = *seed * 1664525u + 1013904223u;
        B[i] = round_f16(((float)(*seed >> 8) / 16777216.0f - 0.5f) * 0.12f);
    }
    mo->A = A;
    mo->B = B;
    mo->rank = rank;
    mo->scale = 4.0f;
}

/* A seeded adapter on every target of every layer of M (lora_free frees it). */
static int lora_make(LoRAWeights *l, const LoadedModel *M, unsigned seed, unsigned long long id) {
    const Config *c = &M->config;
    int q_dim, kv_dim;
    const int lhd = M->moe_config.has_qk_norm && M->moe_config.attn_head_dim > 0
                        ? M->moe_config.attn_head_dim : 0;
    q_dim = lhd ? c->n_heads * lhd : c->dim;
    kv_dim = lhd ? c->n_kv_heads * lhd : config_kv_dim(c);
    memset(l, 0, sizeof(*l));
    l->n_layers = c->n_layers;
    l->rank = 8;
    l->id = id;
    LoRAModule **arr[7] = { &l->q, &l->k, &l->v, &l->o, &l->gate, &l->up, &l->down };
    const int n[7] = { c->dim, c->dim, c->dim, q_dim, c->dim, c->dim, c->hidden_dim };
    const int d[7] = { q_dim, kv_dim, kv_dim, c->dim, c->hidden_dim, c->hidden_dim, c->dim };
    for (int t = 0; t < 7; t++) {
        *arr[t] = (LoRAModule *)calloc((size_t)c->n_layers, sizeof(LoRAModule));
        if (!*arr[t]) return -1;
        for (int k = 0; k < c->n_layers; k++) {
            lora_fill(&(*arr[t])[k], 8, n[t], d[t], &seed);
            if (!(*arr[t])[k].A || !(*arr[t])[k].B) return -1;
        }
    }
    return 0;
}

/* Every module of l at scale s. */
static void lora_scale_set(LoRAWeights *l, float s) {
    LoRAModule *arr[7] = { l->q, l->k, l->v, l->o, l->gate, l->up, l->down };
    for (int t = 0; t < 7; t++)
        for (int k = 0; arr[t] && k < l->n_layers; k++) arr[t][k].scale = s;
}

/* A seeded vector with a direction on every odd layer. */
static int steer_make(SteerVec *v, const LoadedModel *M) {
    const int L = M->config.n_layers, dim = M->config.dim;
    memset(v, 0, sizeof(*v));
    v->n_layers = L;
    v->dim = dim;
    v->v = (float *)calloc((size_t)L * dim, sizeof(float));
    v->has = (uint8_t *)calloc((size_t)L, 1);
    v->inv_norm2 = (float *)calloc((size_t)L, sizeof(float));
    if (!v->v || !v->has || !v->inv_norm2) return -1;
    unsigned seed = 7;
    for (int l = 1; l < L; l += 2) {
        double nn = 0;
        for (int i = 0; i < dim; i++) {
            seed = seed * 1664525u + 1013904223u;
            const float f = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.5f;
            v->v[(size_t)l * dim + i] = f;
            nn += (double)f * f;
        }
        v->has[l] = 1;
        v->inv_norm2[l] = (float)(1.0 / nn);
    }
    return 0;
}

/* The CPU's logits of seq's 8 prompt rows and its 9th row, with ex's adapter and steering. */
static void part23_cpu(LoadedModel *M, ThreadPool *tp, const int *seq, const DvRowExtras *ex,
                       float *out) {
    M->state->current_pos = 0;
    M->state->active_lora = ex->lora;
    M->state->steer = ex->steer;
    const float *lg = NULL;
    for (int p = 0; p < 9; p++)
        lg = transformer_forward(seq[p], p, &M->config, cpu_weights(M), M->state, &M->moe_config,
                                 tp);
    if (lg) memcpy(out, lg, (size_t)M->config.vocab_size * sizeof(float));
    M->state->active_lora = NULL;
    memset(&M->state->steer, 0, sizeof(M->state->steer));
}

/* The test adapters' scale for M: the smallest of 1, 2 and 4 at which adapter a moves the CPU's
 * logits by 0.1 (10 of the cooperative-matrix bound), so the adapters are the same on every
 * device. A stronger adapter on a model it moves this far already (Qwen3-0.6B: 2.0 at scale 4)
 * amplifies any rounding difference 25-50x (the CPU's own scalar tier then misses its ISA
 * tier's logits by 8.5e-5), which is the reference's error, not the part's. */
static void lora_scale_pick(LoadedModel *M, ThreadPool *tp, const int *seq, LoRAWeights *la,
                            LoRAWeights *lb) {
    const int V = M->config.vocab_size;
    float *ref = (float *)malloc((size_t)V * sizeof(float));
    float *base = (float *)malloc((size_t)V * sizeof(float));
    const DvRowExtras none = { NULL, { NULL, 0.0f, STEER_ADD, 0, -1 } };
    float s = 1.0f;
    if (ref && base) {
        part23_cpu(M, tp, seq, &none, base);
        for (; s < 4.0f; s *= 2.0f) {
            lora_scale_set(la, s);
            const DvRowExtras a = { la, { NULL, 0.0f, STEER_ADD, 0, -1 } };
            part23_cpu(M, tp, seq, &a, ref);
            if (rel_l2(ref, base, V) > 0.1) break;
        }
    }
    lora_scale_set(la, s);
    lora_scale_set(lb, s);
    printf("  the test adapters at scale %.0f\n", (double)s);
    free(ref);
    free(base);
}

/* Each slot's 8 prompt rows (one step a slot, its own extras), then one 3-row step of the
 * three slots' 9th rows into gl [3][V]. ex NULL: no extras at all. */
static int part23_gpu(VkModel *g, const int *seq, const DvRowExtras *ex, float *gl) {
    int ps[9], sl[9];
    unsigned char wt[9];
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < 8; i++) { ps[i] = i; sl[i] = s; wt[i] = 0; }
        DvRowExtras e8[8];
        for (int i = 0; ex && i < 8; i++) e8[i] = ex[s];
        if (vk_model_set_extras(g, ex ? e8 : NULL, 8) != 0 ||
            vk_model_forward(g, seq + 9 * s, ps, sl, wt, 8, NULL) != 0)
            return -1;
    }
    int tk[3];
    for (int s = 0; s < 3; s++) { tk[s] = seq[9 * s + 8]; ps[s] = 8; sl[s] = s; wt[s] = 1; }
    if (vk_model_set_extras(g, ex, 3) != 0) return -1;
    return vk_model_forward(g, tk, ps, sl, wt, 3, gl);
}

static void part23_extras(VkCtx *vk, LoadedModel *M, ThreadPool *tp, const int *seq24) {
    char err[256] = "";
    const int V = M->config.vocab_size;
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 3, 64, 24, err,
                                 sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (LoRA and steering)");
    if (!g) return;
    if (!vk_model_extras(g, NULL)) {
        const char *why[2];
        (void)vk_model_extras(g, why);
        printf("  (%s) LoRA and steering skipped\n", why[0]);
        vk_model_free(g);
        return;
    }
    static LoRAWeights la, lb;
    static SteerVec sv;
    int seq[27];
    for (int i = 0; i < 27; i++) seq[i] = seq24[(i * 7) % 24];
    const int made = lora_make(&la, M, 11, 101) == 0 && lora_make(&lb, M, 29, 202) == 0 &&
                     steer_make(&sv, M) == 0;
    TEST_ASSERT(made, "make two adapters and a vector");
    if (made) lora_scale_pick(M, tp, seq, &la, &lb);
    DvRowExtras ex[3];
    memset(ex, 0, sizeof(ex));
    ex[0].lora = &la;
    ex[1].lora = &lb;
    ex[1].steer = (SteerUse){ &sv, 4.0f, STEER_ADD, 0, M->config.n_layers - 1 };
    float *gl = (float *)malloc((size_t)3 * V * sizeof(float));
    float *gp = (float *)malloc((size_t)3 * V * sizeof(float));
    float *ref = (float *)malloc((size_t)V * sizeof(float));
    float *base = (float *)malloc((size_t)V * sizeof(float));
    VkModel *h = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 3, 64, 24, err,
                                 sizeof(err));
    const int ok = made && gl && gp && ref && base && h && part23_gpu(g, seq, ex, gl) == 0 &&
                   part23_gpu(h, seq, NULL, gp) == 0;
    TEST_ASSERT(ok, "gpu steps with and without adapters and steering");
    const double bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3;
    for (int s = 0; ok && s < 3; s++) {
        part23_cpu(M, tp, seq + 9 * s, &ex[s], ref);
        const DvRowExtras none = { NULL, { NULL, 0.0f, STEER_ADD, 0, -1 } };
        part23_cpu(M, tp, seq + 9 * s, &none, base);
        const double e = rel_l2(gl + (size_t)s * V, ref, V), moved = rel_l2(ref, base, V);
        printf("  slot %d (%s): relative L2 %.2e vs the CPU's run with it (bound %.0e); the "
               "extras move the CPU's logits by %.2e\n", s,
               s == 0 ? "adapter a" : s == 1 ? "adapter b, steering" : "none", e, bound, moved);
        TEST_ASSERT(e < bound && argmax(gl + (size_t)s * V, V) == argmax(ref, V),
                    "a part's row with its extras matches the CPU's");
        if (s < 2) TEST_ASSERT(moved > 5 * bound, "the extras move the logits well past the bound");
    }
    TEST_ASSERT(ok && memcmp(gl + 2 * (size_t)V, gp + 2 * (size_t)V, (size_t)V * 4) == 0,
                "a row without extras keeps its bits beside rows with them");
    /* Project mode on slot 1, and a vector the part has met: steer_apply's other branch. */
    ex[1].steer.mode = STEER_PROJECT;
    ex[1].steer.scale = 1.0f;
    const int okp = ok && part23_gpu(g, seq, ex, gl) == 0;
    if (okp) part23_cpu(M, tp, seq + 9, &ex[1], ref);
    const double ep = okp ? rel_l2(gl + (size_t)V, ref, V) : 1.0;
    printf("  slot 1 (adapter b, project): relative L2 %.2e vs the CPU\n", ep);
    TEST_ASSERT(okp && ep < bound && argmax(gl + (size_t)V, V) == argmax(ref, V),
                "steering's project mode matches the CPU's");
    free(gl); free(gp); free(ref); free(base);
    vk_model_free(h);
    vk_model_free(g);
    lora_free(&la);
    lora_free(&lb);
    steer_vec_free(&sv);
}

/* Part 6c (2026-12-06): a step holding a prompt block past ROWS_MAX_SPLIT
 * chunks (slot 1 at 1100 positions: 18 chunks of 64) beside one that splits
 * (slot 0 at 300: 5) must still attend to the long block's whole context.
 * Before the fix the step split by the short block and the long one ran only
 * its first 5 chunks (relative L2 0.37). Slot 1's position 1099 against the
 * CPU. */
static void part6c_long_beside_split(VkCtx *vk, LoadedModel *M, ThreadPool *tp) {
    enum { LONG = 1100, SHORT = 300, C = 32 };
    char err[256] = "";
    int V = M->config.vocab_size;
    setenv("DAVROS_VK_ROWS_SPLIT", "64,64", 1);
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 2, 1200, 2 * C,
                                 err, sizeof(err));
    unsetenv("DAVROS_VK_ROWS_SPLIT");
    TEST_ASSERT(g != NULL, "upload the model (a long block beside a split one)");
    float *gl = (float *)malloc((size_t)V * sizeof(float));
    int tk[2 * C], ps[2 * C], sl[2 * C], ok = g && gl;
    unsigned char wt[2 * C];
    /* Slot 1 alone up to the last chunk; slot 0 alone up to its last chunk.
     * Each position runs once: a recurrent model's state (Qwen3.5) takes a
     * position run twice as two tokens. */
    for (int p0 = 0; ok && p0 < LONG - C; p0 += C) {
        const int k = LONG - C - p0 < C ? LONG - C - p0 : C;
        for (int i = 0; i < k; i++) {
            tk[i] = 100 + (p0 + i) % 500; ps[i] = p0 + i; sl[i] = 1; wt[i] = 0;
        }
        ok = vk_model_forward(g, tk, ps, sl, wt, k, NULL) == 0;
    }
    for (int p0 = 0; ok && p0 < SHORT - C; p0 += C) {
        const int k = SHORT - C - p0 < C ? SHORT - C - p0 : C;
        for (int i = 0; i < k; i++) {
            tk[i] = 3 + (p0 + i) % 700; ps[i] = p0 + i; sl[i] = 0; wt[i] = 0;
        }
        ok = vk_model_forward(g, tk, ps, sl, wt, k, NULL) == 0;
    }
    /* Then one step with both last chunks: slot 0's (5 chunks), slot 1's (18). */
    int n = 0;
    for (int i = 0; i < C; i++, n++) {
        int p = SHORT - C + i;
        tk[n] = 3 + p % 700; ps[n] = p; sl[n] = 0; wt[n] = 0;
    }
    for (int i = 0; i < C; i++, n++) {
        int p = LONG - C + i;
        tk[n] = 100 + p % 500; ps[n] = p; sl[n] = 1; wt[n] = p == LONG - 1;
    }
    ok = ok && vk_model_forward(g, tk, ps, sl, wt, n, gl) == 0;
    TEST_ASSERT(ok, "gpu steps (a long block beside a split one)");
    const float *cl = NULL;
    M->state->current_pos = 0;
    for (int p = 0; ok && p < LONG; p++)
        cl = transformer_forward(100 + p % 500, p, &M->config, cpu_weights(M), M->state,
                                 &M->moe_config, tp);
    if (ok && cl) {
        double bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3, e = rel_l2(gl, cl, V);
        /* With cooperative matrices every 32-row step runs on f16 inputs, and a recurrent
         * state (Gated DeltaNet) carries that rounding over 1100 positions: slot 1 alone in
         * the same steps sat 1.2e-2 from the CPU on the tiny qwen4exp Q8_0, 7e-4 from the
         * mixed step. As part 10: the mix against slot 1's steps run alone at the bound, and
         * a recurrent model against the CPU at a fixed 5e-2. */
        float *solo = (float *)malloc((size_t)V * sizeof(float));
        VkModel *h = NULL;
        const int room = room_for_part(vk, M, 2, 1200, 2 * C, "the long block alone");
        if (room) {
            setenv("DAVROS_VK_ROWS_SPLIT", "64,64", 1);
            h = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 2, 1200, 2 * C, err,
                                sizeof(err));
            unsetenv("DAVROS_VK_ROWS_SPLIT");
        }
        int okh = room && solo && h;
        /* The same chunks as slot 1's above: up to LONG - C, then the last C. */
        for (int p0 = 0, k = 0; okh && p0 < LONG; p0 += k) {
            k = p0 < LONG - C && LONG - C - p0 < C ? LONG - C - p0 : C;
            for (int i = 0; i < k; i++) {
                tk[i] = 100 + (p0 + i) % 500; ps[i] = p0 + i; sl[i] = 1; wt[i] = p0 + i == LONG - 1;
            }
            okh = vk_model_forward(h, tk, ps, sl, wt, k, solo) == 0;
        }
        vk_model_free(h);
        if (room) TEST_ASSERT(okh, "gpu steps (the long block alone)");
        const double es = okh ? rel_l2(gl, solo, V) : 1.0;
        const double bc = moe_is_recurrent(&M->moe_config) && vk_has_coopmat(vk) ? 5e-2 : bound;
        printf("  a block of %d positions beside a split one of %d: relative L2 %.2e vs the "
               "block alone, %.2e vs the CPU (bound %.0e)\n", LONG, SHORT, es, e, bc);
        if (room)
            TEST_ASSERT(es < bound && argmax(gl, V) == argmax(solo, V),
                        "a long block beside a split one matches the block run alone");
        TEST_ASSERT(e < bc && argmax(gl, V) == argmax(cl, V),
                    "a long block beside a split one matches the CPU");
        free(solo);
    }
    free(gl);
    vk_model_free(g);
}

/* Part 5's CPU logits at position 299 on the scalar tier, fed the same 300
 * tokens from position 0 (seq for the first 24), or NULL. The state's logits
 * keep the run's own tier's (the caller's reference may point at them). */
static float *cpu_scalar_299(LoadedModel *M, ThreadPool *tp, const int *seq) {
    const int V = M->config.vocab_size;
    float *out = (float *)malloc((size_t)V * sizeof(float));
    float *keep = (float *)malloc((size_t)V * sizeof(float));
    if (!out || !keep) { free(out); free(keep); return NULL; }
    memcpy(keep, M->state->logits, (size_t)V * sizeof(float));
    char was[32] = "";
    const char *env = getenv("TN_FORCE_BACKEND");
    if (env) snprintf(was, sizeof(was), "%s", env);
    setenv("TN_FORCE_BACKEND", "scalar", 1);
    tn_simd_init();
    const float *l = NULL;
    M->state->current_pos = 0;
    for (int p = 0; p < 300; p++)
        l = transformer_forward(p < 24 ? seq[p] : 100 + p % 500, p, &M->config, cpu_weights(M),
                                M->state, &M->moe_config, tp);
    if (was[0]) setenv("TN_FORCE_BACKEND", was, 1);
    else unsetenv("TN_FORCE_BACKEND");
    tn_simd_init();
    if (l) memcpy(out, l, (size_t)V * sizeof(float));
    memcpy(M->state->logits, keep, (size_t)V * sizeof(float));
    free(keep);
    if (!l) { free(out); return NULL; }
    return out;
}

/* Part 5's reference at position 299 (row 1-70): cl, the CPU's on this run's
 * tier, and cs, the scalar tier's, made on first need. By row 1-64's ruling an
 * ISA tier is part of the device: at a router near tie the tiers part (the
 * tiny qwen4exp at position 292, where AVX2+FMA picks another expert than
 * scalar), and the GPU may side with either. */
typedef struct {
    const float *cl;
    float *cs;
    LoadedModel *M;
    ThreadPool *tp;
    const int *seq;   /* the tokens at positions 0..23 */
} Ref299;

/* Whether g is within bound of the reference with its argmax: of this run's
 * tier, or else of the scalar tier's (whose error is printed). */
static int ref299_match(Ref299 *r, const float *g, double bound) {
    const int V = r->M->config.vocab_size;
    if (rel_l2(g, r->cl, V) < bound && argmax(g, V) == argmax(r->cl, V)) return 1;
    if (!r->cs) r->cs = cpu_scalar_299(r->M, r->tp, r->seq);
    if (!r->cs) return 0;
    const double e = rel_l2(g, r->cs, V);
    printf("    against the CPU's scalar tier: relative L2 %.2e\n", e);
    return e < bound && argmax(g, V) == argmax(r->cs, V);
}

/* Runs the model checks on the model the variable env names too (DAVROS_TEST_MLA_MODEL: a
 * DeepSeek-V3-layout GGUF such as tools/mktiny_mla.py writes; DAVROS_TEST_LFM2_MODEL: an LFM2
 * one from tools/mktiny_lfm2.py), in a child process: the CPU reference weights (cpu_weights)
 * are built once a process, for one model. Returns 1 in the child, which carries on with
 * DAVROS_TEST_MODEL set to that model and neither variable set; 0 in the parent once the
 * child has exited, whose status is one check. what names the family in the messages. Call
 * it before the device is opened. */
static int g_mla_child, g_lfm2_child;
static int model_fork(const char *env, const char *what, const char *tool, int *child) {
    const char *path = getenv(env);
    if (!path || !*path) {
        printf("  skipped: no %s model (%s)\n", what, tool);
        return 0;
    }
#if defined(_WIN32)
    printf("  (no fork on Windows) %s model skipped: run with DAVROS_TEST_MODEL=%s\n", what, path);
    (void)child;
    return 0;
#else
    printf("  %s model %s, in a child process:\n", what, path);
    const pid_t pid = fork();
    if (pid == 0) {
        setenv("DAVROS_TEST_MODEL", path, 1);
        unsetenv("DAVROS_TEST_MLA_MODEL");
        unsetenv("DAVROS_TEST_LFM2_MODEL");
        *child = 1;
        return 1;
    }
    int st = 0;
    const int waited = pid > 0 && waitpid(pid, &st, 0) == pid;
    char msg[96];
    snprintf(msg, sizeof(msg), "the %s model's run (%s) passes", what, env);
    TEST_ASSERT(waited && WIFEXITED(st) && WEXITSTATUS(st) == 0, msg);
    printf("  %s model's run ended (wait status %d)\n", what, st);
    return 0;
#endif
}

#endif

int main(void) {
    /* The same for ternary projections (BitNet, 2026-12-02): the int8 ternary kernels
     * quantize the activation row, which keeps BitNet 2B4T's logits about 0.04 relative L2
     * from the float kernels' (0.37 before row 5-115's fix, when it truncated), while the GPU
     * matches the float kernels at 1.6e-6. On x86, cap the CPU at AVX2 (float) unless the
     * caller set a backend; ARM's dotprod path (int8 too) is left as it is: no ARM host
     * runs this test with a GPU yet. */
    if (!getenv("TN_FORCE_BACKEND")) setenv("TN_FORCE_BACKEND", "avx2", 1);
    setvbuf(stdout, NULL, _IONBF, 0);   /* a run killed by a timeout keeps what it printed */
    tn_simd_init();
    /* The CPU's Q8_0 integer dots round activations to 8 bits (as llama.cpp
     * does); the GPU uses F32 activations. Compare against the CPU's
     * F32-activation Q8_0 kernel, so any difference is the GPU's. */
    tn_q8_0_f32_activations = 1;
#if !defined(DAVROS_HAS_VULKAN)
    printf("  (built without Vulkan: make VULKAN=1) skipped\n");
    TEST_SUMMARY();
#else
    q4k_unpack_roundtrip();
    vk_model_set_host(dv_backend_host());
    supported_refusals();
    dev_tune_table();
    q8_0_conversion();
    if (!model_fork("DAVROS_TEST_MLA_MODEL", "MLA", "tools/mktiny_mla.py", &g_mla_child))
        (void)model_fork("DAVROS_TEST_LFM2_MODEL", "LFM2", "tools/mktiny_lfm2.py", &g_lfm2_child);
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    char err[256] = "";
    const char *dv = getenv("DAVROS_VK_DEVICE");
    setenv("DAVROS_VK_IDOT", "0", 1);
    setenv("DAVROS_VK_KV", "f32", 1);
    /* The parts' prompt runs of 8 to 24 rows take attn_rows.comp on every device, as they
     * say, whatever vk_dev_tune gives this one (16 on a T4). */
    setenv("DAVROS_VK_ATTN_ROWS", "4", 0);
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    if (!vk) { printf("  (no Vulkan device: %s) skipped\n", err); TEST_SUMMARY(); }
    printf("  device: %s\n", vk_device_name(vk));
    ref_q5k = vk_q5k_native(vk);
    vk_model_set_host(dv_backend_host());   /* the module's entry does this when loaded */

    ThreadPool *tp = threadpool_create(4);
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    /* GGUF rows for the device's upload, as a --device server loads them: the
     * Q8_0 16-row and Q4_K expert x8 forms are the CPU's (weights_gguf_r16_realize). */
    weights_gguf_set_r16_defer(1);
    int loaded = load_gguf_model(&M, path, true, 0, tp, false) == TN_OK;
    weights_gguf_set_r16_defer(0);
    TEST_ASSERT(loaded, "load model");
    if (!loaded) { threadpool_destroy(tp); vk_close(vk); TEST_SUMMARY(); }
    if (g_mla_child || g_lfm2_child) {
        const char *mw = vk_model_supported(&M.config, &M.weights, &M.moe_config);
        TEST_ASSERT(g_mla_child ? M.moe_config.has_mla && !mw : M.moe_config.sconv_layers && !mw,
                    g_mla_child ? "the MLA model runs on the GPU"
                                : "the LFM2 model runs on the GPU");
        if (mw) printf("  %s\n", mw);
    }
    const char *why = vk_model_supported(&M.config, &M.weights, &M.moe_config);
    if (!why) (void)cpu_weights(&M);   /* before any upload: it changes a K-quant head */
    if (why) {
        printf("  (model not supported on the GPU: %s) skipped\n", why);
        loaded_model_free(&M); threadpool_destroy(tp); vk_close(vk);
        TEST_SUMMARY();
    }
    int toks[8];
    int tok_ok = prompt_tokens(&M, prompt_texts[0], toks) == 0;
    TEST_ASSERT(tok_ok, "the model's tokenizer gives the 8 prompt tokens");
    if (!tok_ok) {
        cpu_weights_free(&M); loaded_model_free(&M); threadpool_destroy(tp); vk_close(vk);
        TEST_SUMMARY();
    }
    printf("  prompt tokens: %d %d %d %d %d %d %d %d\n", toks[0], toks[1], toks[2], toks[3],
           toks[4], toks[5], toks[6], toks[7]);
    /* DAVROS_VK_TEST_PART=extras: part 23 alone (llvmpipe takes over 25 minutes for all);
     * =swa: part 23c alone; =paged: part 23's paged KV alone. */
    const char *only = getenv("DAVROS_VK_TEST_PART");
    if (only && (strcmp(only, "extras") == 0 || strcmp(only, "swa") == 0 ||
                 strcmp(only, "paged") == 0)) {
        int seq[24];
        for (int i = 0; i < 24; i++) seq[i] = toks[i % 8];
        if (strcmp(only, "swa") == 0) part23c_paged_swa(vk, &M);
        else if (strcmp(only, "paged") == 0) part23_paged(vk, &M);
        else part23_extras(vk, &M, tp, seq);
        cpu_weights_free(&M); loaded_model_free(&M); threadpool_destroy(tp); vk_close(vk);
        TEST_SUMMARY();
    }
    int max_seq = 320, V = M.config.vocab_size;
    VkModel *gm = vk_model_create(vk, &M.config, &M.weights, &M.moe_config, 2, max_seq, 32, err, sizeof(err));
    TEST_ASSERT(gm != NULL, "upload the model");
    if (!gm) {
        printf("  %s\n", err);
        cpu_weights_free(&M); loaded_model_free(&M); threadpool_destroy(tp); vk_close(vk);
        TEST_SUMMARY();
    }
    printf("  device memory: %.1f MB\n", (double)vk_model_device_bytes(gm) / 1e6);
    int own5 = -1;
    if (vk_model_q5k_form(gm, &own5) > 0) {
        printf("  Q5_K on the device: %s (vk_q5k_native)\n", own5 ? "own format" : "Q8_0 copy");
        TEST_ASSERT(own5 == ref_q5k, "the part keeps Q5_K in the form the reference follows");
    }
    TEST_ASSERT(vk_model_q5k_form(gm, NULL) == 0 || has_q5k(&M),
                "a part counts Q5_K projections only for a model that has them");
    part_count_check(vk, &M);
    part_q5k_forms(&M, tp, toks);
    part_kq_probe(&M);

    /* 1. One row at a time, slot 0, positions 0..7: logits vs the CPU. */
    float *gl = (float *)malloc((size_t)24 * V * sizeof(float));
    double worst = 0;
    int same_top = 1;
    M.state->current_pos = 0;
    for (int p = 0; p < 8; p++) {
        int slot = 0;
        unsigned char want = 1;
        TEST_ASSERT(vk_model_forward(gm, &toks[p], &p, &slot, &want, 1, gl) == 0, "gpu step");
        const float *cl = transformer_forward(toks[p], p, &M.config, cpu_weights(&M), M.state, &M.moe_config, tp);
        double e = rel_l2(gl, cl, V);
        if (e > worst) worst = e;
        if (argmax(gl, V) != argmax(cl, V)) same_top = 0;
    }
    printf("  single rows: worst relative L2 %.2e, argmax %s\n", worst, same_top ? "same" : "differs");
    TEST_ASSERT(worst < 1e-3, "single-row logits match the CPU (relative L2 < 1e-3)");
    TEST_ASSERT(same_top, "single-row argmax matches the CPU at every position");

    /* 2. A batch: slot 1 prefills the same 8 tokens in one step; its last
     * row's logits equal slot 0's position-7 logits (same history). */
    int pos8[8], slot8[8];
    unsigned char want8[8];
    for (int i = 0; i < 8; i++) { pos8[i] = i; slot8[i] = 1; want8[i] = i == 7; }
    TEST_ASSERT(vk_model_forward(gm, toks, pos8, slot8, want8, 8, gl + V) == 0, "gpu prefill step");
    const float *cl = M.state->logits;   /* CPU position 7 from part 1 */
    double eb = rel_l2(gl + V, cl, V);
    /* 8 rows run on the cooperative-matrix matmul where the device has it
     * (f16 inputs: bound 1e-2, see part 4). */
    printf("  batched prefill: relative L2 %.2e vs the CPU\n", eb);
    TEST_ASSERT(eb < (vk_has_coopmat(vk) ? 1e-2 : 1e-3) && argmax(gl + V, V) == argmax(cl, V),
                "batched prefill matches one-row steps");

    /* 3. Greedy 16 tokens: GPU (slot 0, continuing at 8) vs CPU. */
    int gt = argmax(cl, V), ct = gt, same = 1;
    int seq[24];
    memcpy(seq, toks, sizeof(toks));
    for (int p = 8; p < 24; p++) {
        int slot = 0;
        unsigned char want = 1;
        seq[p] = gt;
        TEST_ASSERT(vk_model_forward(gm, &gt, &p, &slot, &want, 1, gl) == 0, "gpu decode");
        const float *c2 = transformer_forward(ct, p, &M.config, cpu_weights(&M), M.state, &M.moe_config, tp);
        gt = argmax(gl, V);
        ct = argmax(c2, V);
        if (gt != ct) { same = 0; printf("  diverged at position %d: gpu %d cpu %d\n", p, gt, ct); break; }
    }
    TEST_ASSERT(same, "greedy decode: same 16 tokens on the GPU and the CPU");
    {
        /* The decode steps above replayed one stored recording. Step slot 0
         * at position 23 again, replayed, then the same step with the cache
         * off, which records it afresh: the logits must be identical (KV
         * position 23 is rewritten with the same values both times). A new
         * shape in between (2 rows) records; the 1-row step replays again. */
        unsigned long long rep, rec;
        vk_cmd_cache_stats(vk, &rep, &rec);
        printf("  command-buffer cache: %llu replays, %llu recordings\n", rep, rec);
        TEST_ASSERT(rep >= 10, "decode steps replay a stored recording");
        /* A recurrent model (Qwen3.5) advances its state at every step of a
         * position, so the step it repeats is slot 1's first: a position-0
         * row starts from a zero state each time. */
        const int recur = moe_is_recurrent(&M.moe_config);
        int p = recur ? 0 : 23, slot = recur ? 1 : 0, tk = seq[p];
        unsigned char want = 1;
        float *a = (float *)malloc((size_t)V * sizeof(float)), *b = (float *)malloc((size_t)V * sizeof(float));
        TEST_ASSERT(vk_model_forward(gm, &tk, &p, &slot, &want, 1, a) == 0, "replayed step");
        unsigned long long rec0 = 0;
        vk_cmd_cache_stats(vk, &rep, &rec0);
        int tk2[2] = { tk, tk }, p2[2] = { p, p }, s2[2] = { slot, slot };
        unsigned char w2[2] = { 1, 1 };
        TEST_ASSERT(vk_model_forward(gm, tk2, p2, s2, w2, 2, gl) == 0, "two-row step");
        vk_cmd_cache_stats(vk, &rep, &rec);
        TEST_ASSERT(rec == rec0 + 1, "a new shape records once");
        unsigned long long rep0 = rep;
        TEST_ASSERT(vk_model_forward(gm, &tk, &p, &slot, &want, 1, b) == 0, "1-row step again");
        vk_cmd_cache_stats(vk, &rep, &rec);
        TEST_ASSERT(rep == rep0 + 1, "the 1-row shape replays after another shape");
        TEST_ASSERT(memcmp(a, b, (size_t)V * sizeof(float)) == 0, "replay after another shape: same logits");
        vk_cmd_cache_set(vk, 0);
        TEST_ASSERT(vk_model_forward(gm, &tk, &p, &slot, &want, 1, b) == 0, "freshly recorded step");
        vk_cmd_cache_set(vk, 1);
        TEST_ASSERT(memcmp(a, b, (size_t)V * sizeof(float)) == 0, "replayed and recorded steps: same logits");
        free(a); free(b);
    }

    /* 4. 24 rows in one step (the tiled matmul, more than 16 rows) with
     * logits on every row: slot 1 replays the 24 tokens; the last row equals
     * the CPU's position-23 logits. With cooperative matrices the matmul
     * rounds activations to f16 (as llama.cpp's does), so the bound is looser
     * there; tests/test_vk_ops.c checks that kernel exactly against an
     * f16-rounded reference. */
    if (same) {
        int pos24[24], slot24[24];
        unsigned char want24[24];
        for (int i = 0; i < 24; i++) { pos24[i] = i; slot24[i] = 1; want24[i] = 1; }
        TEST_ASSERT(vk_model_forward(gm, seq, pos24, slot24, want24, 24, gl) == 0, "gpu 24-row step");
        double e24 = rel_l2(gl + (size_t)23 * V, M.state->logits, V);
        double bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3;
        printf("  24-row step (%s): relative L2 %.2e vs the CPU\n",
               vk_has_coopmat(vk) ? "cooperative matrices, f16 inputs" : "f32", e24);
        TEST_ASSERT(e24 < bound && argmax(gl + (size_t)23 * V, V) == argmax(M.state->logits, V),
                    "24-row step (tiled matmul) matches the CPU");
    }

    /* 4b. More rows wanting logits than one classifier pass takes (64,
     * 2026-11-29): 70 rows, the 24 tokens of part 4 at positions 0-23 in
     * slots 0, 1 and 2 (22 rows in slot 2). Each slot's rows are its own
     * prompt run, so their logits are the 24-row step's run for run: rows
     * 64-69 (slot 2's last six, from the second pass) must equal rows
     * 16-21 of part 4's step on the same kernels (8-bit or f32
     * activations at 70 rows and 24 alike only on the f32 kernels:
     * DAVROS_VK_IDOT=0 here). */
    if (same) {
        VkModel *g70 = vk_model_create(vk, &M.config, &M.weights, &M.moe_config, 3, 32, 70, err,
                                       sizeof(err));
        /* A second copy of the model: a big one (Mistral-7B Q4_K_M on 8
         * GB) does not fit beside part 1's, as part 11 notes. */
        if (!g70) printf("  (%s) 70-row classifier passes skipped\n", err);
        float *l70 = (float *)malloc((size_t)70 * V * sizeof(float));
        float *l24 = (float *)malloc((size_t)24 * V * sizeof(float));
        if (g70 && l70 && l24) {
            int t70[70], p70[70], s70[70];
            unsigned char w70[70];
            for (int i = 0; i < 70; i++) {
                t70[i] = seq[i % 24]; p70[i] = i % 24; s70[i] = i / 24; w70[i] = 1;
            }
            TEST_ASSERT(vk_model_forward(g70, t70, p70, s70, w70, 70, l70) == 0, "gpu 70-row step");
            int ps24[24], sl24[24];
            unsigned char w24[24];
            for (int i = 0; i < 24; i++) { ps24[i] = i; sl24[i] = 0; w24[i] = 1; }
            TEST_ASSERT(vk_model_forward(g70, seq, ps24, sl24, w24, 24, l24) == 0,
                        "gpu 24-row step (same part)");
            double e = 0;
            for (int i = 64; i < 70; i++) {
                double ei = rel_l2(l70 + (size_t)i * V, l24 + (size_t)(i % 24) * V, V);
                if (ei > e) e = ei;
            }
            /* Every pass runs the kernels of all 70 rows (2026-11-30), so
             * where 24 and 70 rows take the same kernels the rows match
             * bit for bit. */
            int same_k = vk_model_same_kernel_rows(g70, 24) >= 70, exact = 1;
            for (int i = 64; i < 70; i++)
                exact &= memcmp(l70 + (size_t)i * V, l24 + (size_t)(i % 24) * V,
                                (size_t)V * sizeof(float)) == 0;
            printf("  70 rows wanting logits (two classifier passes): rows 64-69 vs a 24-row step, "
                   "worst relative L2 %.2e, %s (%s kernels)\n", e,
                   exact ? "same bits" : "not the same bits", same_k ? "same" : "other");
            TEST_ASSERT(e < 1e-5, "the second classifier pass's logits match a 24-row step's");
            if (same_k)
                TEST_ASSERT(exact, "on the same kernels, the second pass's rows have the 24-row "
                                   "step's bits");
        }
        free(l70); free(l24);
        vk_model_free(g70);
    }

    /* 5. A long context: slot 0 continues from position 24 to 299 in
     * 32-row steps (attention over three 128-position tiles); its last
     * logits against the CPU fed the same tokens one at a time.
     * 6. The GQA-grouped attention kernel (one workgroup per KV head):
     * slot 1 replays all 300 tokens in 32-row steps; its last logits must
     * equal the CPU's at position 299 (the same history).
     * The GPU steps of both run first, back to back, and the CPU reference
     * after them: a GPU idle for 5 s while the CPU works (276 positions
     * under ASan) is powered down by nouveau's runtime PM, and its steps
     * then run slower or fail (2026-11-25, NVK on a GTX 1050 Ti). */
    if (same) {
        int tk[32], ps[32], s0[32];
        unsigned char wt[32];
        float *g5 = (float *)malloc((size_t)V * sizeof(float));
        for (int p0 = 24; p0 < 300; p0 += 32) {
            int n = 300 - p0 < 32 ? 300 - p0 : 32;
            for (int i = 0; i < n; i++) { tk[i] = 100 + (p0 + i) % 500; ps[i] = p0 + i; s0[i] = 0; wt[i] = i == n - 1; }
            TEST_ASSERT(vk_model_forward(gm, tk, ps, s0, wt, n, g5) == 0, "gpu long-context step");
        }
        int gqa = vk_model_set_attention(gm, VK_ATTN_GQA) == 0;
        if (gqa) {
            int seq300[300];
            for (int i = 0; i < 24; i++) seq300[i] = seq[i];
            for (int i = 24; i < 300; i++) seq300[i] = 100 + i % 500;
            for (int p0 = 0; p0 < 300; p0 += 32) {
                int n = 300 - p0 < 32 ? 300 - p0 : 32;
                memset(wt, 0, sizeof(wt));
                wt[n - 1] = 1;
                for (int i = 0; i < n; i++) {
                    tk[i] = seq300[p0 + i]; ps[i] = p0 + i; s0[i] = 1;
                }
                TEST_ASSERT(vk_model_forward(gm, tk, ps, s0, wt, n, gl) == 0, "gpu GQA attention step");
            }
            vk_model_set_attention(gm, VK_ATTN_HEAD);
        }
        const float *cl5 = NULL;
        for (int p = 24; p < 300; p++)
            cl5 = transformer_forward(100 + p % 500, p, &M.config, cpu_weights(&M), M.state, &M.moe_config, tp);
        double bound = vk_has_coopmat(vk) ? 1e-2 : 1e-3;
        Ref299 r299 = { cl5, NULL, &M, tp, seq };
        double e5 = rel_l2(g5, cl5, V);
        printf("  position 299 (three attention tiles): relative L2 %.2e vs the CPU\n", e5);
        TEST_ASSERT(ref299_match(&r299, g5, bound),
                    "long context (multi-tile attention) matches the CPU");
        if (gqa) {
            double e6 = rel_l2(gl, cl5, V);
            printf("  GQA-grouped attention, position 299: relative L2 %.2e vs the CPU\n", e6);
            TEST_ASSERT(ref299_match(&r299, gl, bound), "GQA-grouped attention matches the CPU");
        } else {
            printf("  (GQA-grouped attention: more than 8 query heads per KV head) skipped\n");
        }
        free(g5);
        /* 6b (2026-12-02): the same 300 positions on a model whose attn_rows splits each
         * 32-row run's context into chunks of 64 (DAVROS_VK_ROWS_SPLIT, a model's own
         * setting): position 299 against the CPU, as above, with the split's 5 chunks. */
        setenv("DAVROS_VK_ROWS_SPLIT", "64,64", 1);
        char es[256] = "";
        VkModel *gs = vk_model_create(vk, &M.config, &M.weights, &M.moe_config, 1, 320, 32, es,
                                      sizeof(es));
        unsetenv("DAVROS_VK_ROWS_SPLIT");
        TEST_ASSERT(gs != NULL, "upload the model (attn_rows split)");
        float *g6 = (float *)malloc((size_t)V * sizeof(float));
        for (int p0 = 0; gs && g6 && p0 < 300; p0 += 32) {
            int n = 300 - p0 < 32 ? 300 - p0 : 32;
            for (int i = 0; i < n; i++) {
                tk[i] = p0 + i < 24 ? seq[p0 + i] : 100 + (p0 + i) % 500;
                ps[i] = p0 + i; s0[i] = 0; wt[i] = i == n - 1;
            }
            TEST_ASSERT(vk_model_forward(gs, tk, ps, s0, wt, n, g6) == 0, "gpu split-K step");
        }
        if (gs && g6) {
            double e7 = rel_l2(g6, cl5, V);
            printf("  attn_rows split-K (chunks of 64), position 299: relative L2 %.2e vs the "
                   "CPU\n", e7);
            TEST_ASSERT(ref299_match(&r299, g6, bound), "attn_rows split-K matches the CPU");
        }
        free(g6);
        free(r299.cs);
        vk_model_free(gs);
        part6c_long_beside_split(vk, &M, tp);
    }

    /* 7. 8-bit activations: a second context with integer dots runs the 24
     * tokens of part 3 one row at a time. Rounding activations to 8 bits
     * moves logits by a few percent, so the reference is the CPU's own
     * 8-bit path (its default for Q8_0): both are scored against the CPU's
     * f32-activation logits, and the GPU must be no further off (mean KL
     * divergence of the next-token distributions, and argmax agreement).
     * The CPU's 8-bit run takes the model's own weights: for a K-quant
     * model (2026-11-30: Q4_K and Q6_K on matvec_kq) the reference
     * (cpu_weights) holds F32 copies, which no 8-bit path rounds, while
     * the CPU's own Q4_K and Q6_K kernels round activations to 8 bits
     * (Q8_K). For the others the two are the same weights. */
    if (same) {
        setenv("DAVROS_VK_IDOT", "1", 1);
        VkCtx *vk8 = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
        if (vk8 && vk_has_idot(vk8)) part_count_check(vk8, &M);
        VkModel *g8 = vk8 && vk_has_idot(vk8) ? vk_model_create(vk8, &M.config, &M.weights, &M.moe_config, 1, max_seq, 32, err, sizeof(err)) : NULL;
        float *ref = (float *)malloc((size_t)24 * V * sizeof(float));
        double kl_cpu7 = 0, kc7[24] = { 0 };   /* kc7: part 7's CPU KL at each position, for 7b */
        double mg7[24] = { 0 };   /* the f32 reference's top-2 margins (kl_8bit_check) */
        int agree_cpu7 = 24;
        int kq_model = 0;   /* Q4_K or Q6_K projections: part 7's and 7b's bound is 1e-2 */
        if (g8 && ref) {
            M.state->current_pos = 0;
            for (int p = 0; p < 24; p++)
                memcpy(ref + (size_t)p * V, transformer_forward(seq[p], p, &M.config, cpu_weights(&M), M.state, &M.moe_config, tp),
                       (size_t)V * sizeof(float));
            top2_margins(ref, 24, V, mg7);
            double kl_cpu = 0, kl_gpu = 0, kg7[24];
            int agree_cpu = 0, agree_gpu = 0;
            tn_q8_0_f32_activations = 0;
            M.state->current_pos = 0;
            for (int p = 0; p < 24; p++) {
                const float *c7 = transformer_forward(seq[p], p, &M.config, &M.weights, M.state,
                                                      &M.moe_config, tp);
                kc7[p] = kl_div(ref + (size_t)p * V, c7, V);
                kl_cpu += kc7[p] / 24;
                agree_cpu += argmax(c7, V) == argmax(ref + (size_t)p * V, V);
            }
            tn_q8_0_f32_activations = 1;
            for (int p = 0; p < 24; p++) {
                int slot = 0;
                unsigned char want = 1;
                TEST_ASSERT(vk_model_forward(g8, &seq[p], &p, &slot, &want, 1, gl) == 0, "gpu 8-bit step");
                kg7[p] = kl_div(ref + (size_t)p * V, gl, V);
                kl_gpu += kg7[p] / 24;
                agree_gpu += argmax(gl, V) == argmax(ref + (size_t)p * V, V);
            }
            printf("  8-bit activations vs f32: GPU mean KL %.2e nats, argmax %d/24; CPU 8-bit %.2e, %d/24\n",
                   kl_gpu, agree_gpu, kl_cpu, agree_cpu);
            /* The CPU's Q4_K and Q6_K kernels round activations in 256-element
             * blocks (Q8_K), far coarser than quant_q8's 32 (SmolLM2-1.7B
             * Q4_K_M: mean KL 1.28 nats on the CPU, 3.1e-3 on the GPU), so
             * for a K-quant model the bound is the GPU's own 8-bit error on
             * Q8_0 models (2.6e-3 to 2.9e-3) with room: 1e-2. */
            for (int l = 0; l < M.config.n_layers; l++)
                kq_model |= M.weights.wq_type[l] == WEIGHT_TYPE_Q4K ||
                            M.weights.wq_type[l] == WEIGHT_TYPE_Q4K_X8 ||
                            M.weights.wq_type[l] == WEIGHT_TYPE_Q5K ||
                            M.weights.w2_type[l] == WEIGHT_TYPE_Q6K ||
                            M.weights.wv_type[l] == WEIGHT_TYPE_Q6K;
            /* A tiny random MoE (the Gemma 4 26B-layout test models) flips router picks at
             * near ties under any 8-bit rounding: where the CPU's own 8-bit path misses the
             * bounds below, the GPU is held to that path's error instead. */
            const int moe_ties = M.moe_config.is_moe && (agree_cpu < 18 || kl_cpu >= 1e-2);
            if (kq_model && !moe_ties)
                TEST_ASSERT(kl_gpu < 1e-2,
                            "8-bit activations (K-quants): GPU mean KL divergence under 1e-2 nats");
            else
                kl_8bit_check("8-bit activations", kc7, kg7, mg7, 24);
            /* Near-tie positions flip either way (SmolLM2-1.7B: 21/24 on an RTX, 22 on an Iris Xe, 23
             * on the CPU); a wrong scale or layout flips most of them. */
            const int floor7 = moe_ties && agree_cpu < 18 ? agree_cpu - 2 : 18;
            agree_cpu7 = agree_cpu;
            TEST_ASSERT(agree_gpu >= floor7,
                        "8-bit activations: GPU argmax matches f32 at 18 of 24 positions or more "
                        "(a router-tie MoE: the CPU 8-bit path's count less 2)");
            kl_cpu7 = kl_cpu;
        } else {
            printf("  (%s) 8-bit activations skipped\n", vk8 && !vk_has_idot(vk8) ? "no integer dot products on this device" : err);
        }
        /* 7b. The same 24 tokens as one prompt step on matmul_q8 (2026-11-29:
         * the tiled integer-dot matmul past the matvec_q8 bound, forced on
         * with a bound of 8 rows so every device with the 8-bit path runs
         * it): each row's distribution as close to the f32 one as the CPU's
         * 8-bit path. */
        /* As part12b: a GPU whose integer dots are emulated (i915 on a UHD
         * 630) hangs on a forced matmul_q8 step over a 248k-token head
         * (Qwen3.5, i915 "GPU HANG", row 1-13); llvmpipe covers the path. */
        unsetenv("DAVROS_VK_IDOT");
        VkCtx *pv7 = vk8 ? vk_open(dv ? atoi(dv) : -1, err, sizeof(err)) : NULL;
        const int run7 = pv7 && (vk_has_idot(pv7) || vk_is_cpu_device(pv7) ||
                                 (size_t)M.config.vocab_size * M.config.dim < 100000000u);
        if (pv7) vk_close(pv7);
        setenv("DAVROS_VK_IDOT", "1", 1);
        if (g8 && ref && !run7)
            printf("  (integer dots emulated on this GPU, a large head) matmul_q8 prompt step "
                   "skipped\n");
        /* kl_cm: the same 24 tokens as one prompt step on vk (f32 activations), which with
         * cooperative matrices runs the dense matmuls on f16 inputs: the model's own f16
         * rounding error. It is checked on its own against a cap that does not depend on the
         * device, and it scales 7b's bound for a model with no CPU 8-bit reference below, so
         * a broken cooperative-matrix path cannot loosen that bound past the cap. */
        double kl_cm = -1;
        const int q8w = has_8bit_weights(&M);
        if (ref && vk_has_coopmat(vk) &&
            room_for_part(vk, &M, 1, max_seq, 32, "the f16 cooperative-matrix prompt step")) {
            VkModel *gc = vk_model_create(vk, &M.config, &M.weights, &M.moe_config, 1, max_seq, 32,
                                          err, sizeof(err));
            float *all = (float *)malloc((size_t)24 * V * sizeof(float));
            int ps[24], sl[24], agree = 0;
            unsigned char wt[24];
            for (int p = 0; p < 24; p++) { ps[p] = p; sl[p] = 0; wt[p] = 1; }
            TEST_ASSERT(gc && all && vk_model_forward(gc, seq, ps, sl, wt, 24, all) == 0,
                        "gpu 24-row step on the f16 cooperative-matrix matmul");
            if (gc && all) {
                kl_cm = 0;
                for (int p = 0; p < 24; p++) {
                    kl_cm += kl_div(ref + (size_t)p * V, all + (size_t)p * V, V) / 24;
                    agree += argmax(all + (size_t)p * V, V) == argmax(ref + (size_t)p * V, V);
                }
                printf("  f16 cooperative-matrix 24-row prompt step vs f32: kl_cm %.2e nats, "
                       "argmax %d/24 (cap 1e-2, 18/24)\n", kl_cm, agree);
                TEST_ASSERT(kl_cm < 1e-2 && agree >= 18,
                            "f16 cooperative matrices: a prompt step's mean KL under 1e-2 nats, "
                            "argmax at 18 of 24 or more");
            }
            free(all);
            vk_model_free(gc);
        }
        /* Without 8-bit weights 7b's step is that same f16 matmul, and its number kl_cm. */
        const int only_cm = !q8w && kl_cm >= 0;
        if (g8 && ref && run7 && only_cm)
            printf("  matmul_q8(_cm): no 8-bit projections in this model (the step is the f16 "
                   "coopmat path, checked as kl_cm)\n");
        for (int cm = 0; g8 && ref && run7 && !only_cm && cm < 1 + vk_has_coopmat_s8(vk8); cm++) {
            /* cm: the same on matmul_q8_cm, int8 cooperative matrices (2026-11-30). */
            const char *kern = cm ? "matmul_q8_cm" : "matmul_q8";
            if (!room_for_part(vk8, &M, 1, max_seq, 32, kern)) continue;
            setenv("DAVROS_VK_Q8MM", cm ? "cm" : "1", 1);
            setenv("DAVROS_VK_MV_Q8_ROWS", "8", 1);
            VkModel *gq = vk_model_create(vk8, &M.config, &M.weights, &M.moe_config, 1, max_seq, 32,
                                          err, sizeof(err));
            unsetenv("DAVROS_VK_Q8MM");
            unsetenv("DAVROS_VK_MV_Q8_ROWS");
            float *all = (float *)malloc((size_t)24 * V * sizeof(float));
            TEST_ASSERT(gq && all, "upload the model (matmul_q8 or matmul_q8_cm)");
            /* matmul_q8 exists only beside matvec_q8, which needs a required
             * subgroup size: on a device without one (RADV on GCN: the HD
             * 7970s, the Vega M) the step runs the f32 kernels, and the
             * comparison would test nothing. */
            uint32_t sg7_lo = 0, sg7_hi = 0;
            vk_subgroup_range(vk8, &sg7_lo, &sg7_hi);
            if (gq && all && sg7_lo == 0) {
                printf("  (no subgroup size control: no matmul_q8 on this device) "
                       "matmul_q8 prompt step skipped\n");
            } else if (gq && all) {
                int ps[24], sl[24];
                unsigned char wt[24];
                for (int p = 0; p < 24; p++) { ps[p] = p; sl[p] = 0; wt[p] = 1; }
                TEST_ASSERT(vk_model_forward(gq, seq, ps, sl, wt, 24, all) == 0,
                            "gpu 24-row step on matmul_q8(_cm)");
                double kl = 0, kg7b[24];
                int agree = 0;
                for (int p = 0; p < 24; p++) {
                    kg7b[p] = kl_div(ref + (size_t)p * V, all + (size_t)p * V, V);
                    kl += kg7b[p] / 24;
                    agree += argmax(all + (size_t)p * V, V) == argmax(ref + (size_t)p * V, V);
                }
                /* A CPU 8-bit path that rounds nothing (KL 0) gives no scale for the f16
                 * matmuls the step also runs: there the device's own kl_cm does, capped. */
                double b7 = 2 * kl_cpu7 + 1e-4;
                if (kl_cpu7 == 0 && kl_cm >= 0) b7 = fmin(2 * kl_cm + 1e-4, 1e-2);
                printf("  %s 24-row prompt step vs f32: GPU mean KL %.2e nats, argmax %d/24 "
                       "(CPU 8-bit %.2e, kl_cm %.2e, bound %.2e)\n",
                       kern, kl, agree, kl_cpu7, kl_cm, b7);
                /* As part 7, for a router-tie MoE as well. */
                const int moe_ties = M.moe_config.is_moe && (agree_cpu7 < 18 || kl_cpu7 >= 1e-2);
                /* The CPU's K-quant kernels round in 256-element blocks: part 7. */
                if (kq_model && !moe_ties)
                    TEST_ASSERT(kl < 1e-2, "matmul_q8(_cm), K-quants: a prompt step's mean KL "
                                           "divergence under 1e-2 nats");
                else if (kl_cpu7 == 0)
                    TEST_ASSERT(kl <= b7, "matmul_q8(_cm): a prompt step within 2x the CPU 8-bit "
                                          "path's KL divergence (or kl_cm's, capped at 1e-2)");
                else
                    kl_8bit_check(kern, kc7, kg7b, mg7, 24);
                const int floor7 = moe_ties && agree_cpu7 < 18 ? agree_cpu7 - 2 : 18;
                TEST_ASSERT(agree >= floor7,
                            "matmul_q8(_cm): argmax matches f32 at 18 of 24 positions or more");
            }
            free(all);
            vk_model_free(gq);
        }
        free(ref);
        vk_model_free(g8);
        vk_close(vk8);
    }

    /* A model whose weights show it needs its MoEConfig is refused without one: experts, or a
     * per-head QK norm (Qwen3). A head width of its own with no QK norm (Gemma 2) does not
     * show in the weights, so DvPartSpec.mc's contract alone covers it: without its MoEConfig
     * the upload would size the projections as dim / heads and read past them. */
    if (M.weights.moe_gate_w ||
        (M.weights.qwen3moe_attn_q_norm && M.weights.qwen3moe_attn_q_norm[0])) {
        VkModel *nm = vk_model_create(vk, &M.config, &M.weights, NULL, 1, 64, 1, err, sizeof(err));
        TEST_ASSERT(nm == NULL, "a MoE or Qwen3 model without its MoEConfig is refused");
        vk_model_free(nm);
    }

    /* 11. The host's fence wait (2026-11-20, DvHost.wait_offload since
     * 2026-12-02; the path of drivers without SYNC_FD export, as on an
     * L4): steps through dv_part_begin on a context with the path forced on
     * hand the host a bounded wait and no fd; the host's wait (or end's,
     * where nobody took it) gives the logits of the synchronous steps, bit
     * for bit. A failed wait fails the step. */
    if (same) {
        setenv("DAVROS_VK_FENCE_WAITER", "1", 1);
        setenv("DAVROS_VK_IDOT", "0", 1);   /* as vk (part 7 turned it on) */
        VkCtx *vw = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
        unsetenv("DAVROS_VK_FENCE_WAITER");
        /* Two more copies of the model: a big one may not fit beside part 1's. */
        const int room = vw && room_for_part(vw, &M, 2, max_seq, 32, "the host fence wait");
        VkModel *gw = room ? vk_model_create(vw, &M.config, &M.weights, &M.moe_config, 1, max_seq,
                                             32, err, sizeof(err)) : NULL;
        VkModel *gs = room ? vk_model_create(vk, &M.config, &M.weights, &M.moe_config, 1, max_seq,
                                             32, err, sizeof(err)) : NULL;
        int run = gw && gs;
        TEST_ASSERT(vw && vk_has_wait_offload(vw) && !vk_has_fence_fd(vw),
                    "a context whose fence waits go to the host");
        if (room && !run) printf("  (%s) host fence wait skipped\n", err);
        float *a = (float *)malloc((size_t)V * sizeof(float)), *b = (float *)malloc((size_t)V * sizeof(float));
        DvBackendOps ops;
        memset(&ops, 0, sizeof(ops));
        ops.begin = waiter_begin;
        int taken = 0, same_bits = 1;
        for (int p = 0; run && p < 24; p++) {
            int slot = 0;
            unsigned char want = 1;
            TEST_ASSERT(vk_model_forward(gs, &seq[p], &p, &slot, &want, 1, a) == 0, "synchronous step");
            DvStep st = { 1, &seq[p], NULL, &p, &slot, &want, NULL, NULL, NULL, NULL };
            DvFence f;
            TEST_ASSERT(dv_part_begin(&ops, (DvPart *)(void *)gw, &st, &f) == 0 && f.fd < 0,
                        "host-wait step begin");
            /* Odd steps: the host waits. Even ones: nobody does, end waits. */
            if (f.fn && (p & 1)) {
                taken++;
                int r0 = f.fn(f.arg, 0);
                TEST_ASSERT(r0 == 0 || r0 == 1, "a wait of 0 ns returns at once");
                TEST_ASSERT(dv_fence_wait_any(&f, 60000) == 0,
                            "the host's wait sees the step done");
            }
            TEST_ASSERT(vk_model_forward_end(gw, b) == 0, "host-wait step end");
            same_bits &= memcmp(a, b, (size_t)V * sizeof(float)) == 0;
        }
        if (run) {
            printf("  host fence wait: 24 steps, %d waited by the host, logits %s\n", taken,
                   same_bits ? "same bits" : "differ");
            TEST_ASSERT(taken == 12, "every step offers the host its wait");
            TEST_ASSERT(same_bits, "host-wait steps give the synchronous steps' logits");
        }
        /* A failed fence wait (device lost) fails the step: no logits. */
        for (int k = 0; run && k < 2; k++) {
            int p = 0, slot = 0;
            unsigned char want = 1;
            vk_test_fail_next_wait(vw);
            DvStep st = { 1, &seq[p], NULL, &p, &slot, &want, NULL, NULL, NULL, NULL };
            DvFence f;
            TEST_ASSERT(dv_part_begin(&ops, (DvPart *)(void *)gw, &st, &f) == 0,
                        "failing step begin");
            if (k == 0)
                TEST_ASSERT(dv_fence_wait_any(&f, 60000) != 0,
                            "the host's wait reports the failure");
            if (k == 0) TEST_ASSERT(vk_model_forward_end(gw, b) != 0, "a failed fence wait fails the step");
            else TEST_ASSERT(vk_model_forward_end_view(gw) == NULL, "a failed fence wait gives no logits view");
        }
        if (run) {
            int p = 0, slot = 0;
            unsigned char want = 1;
            TEST_ASSERT(vk_model_forward(gw, &seq[p], &p, &slot, &want, 1, b) == 0, "the step after a failed wait runs");
        }
        free(a); free(b);
        vk_model_free(gw); vk_model_free(gs); vk_close(vw);
    }

    /* 11b. The same on the sync_file path (2026-12-04): a step whose fence
     * signalled with an error (a cancelled request, a GPU reset) fails at
     * end though its fd polls readable, and the next step runs. A sync_file
     * is Linux's (vk.c exports none elsewhere). */
#if !defined(_WIN32)
    if (same && vk_has_fence_fd(vk)) {
        int p = 0, slot = 0, fd = -1;
        unsigned char want = 1;
        TEST_ASSERT(vk_model_forward_begin(gm, &seq[p], &p, &slot, &want, 1, &fd) == 0,
                    "sync_file step begin");
        if (fd >= 0) {   /* -1: done before the export, no sync_file to fail */
            vk_test_fail_next_wait(vk);
            TEST_ASSERT(dv_fence_wait(fd) == 0, "the failed step's sync_file polls readable");
            close(fd);
            TEST_ASSERT(vk_model_forward_end(gm, gl) != 0,
                        "a sync_file step that failed fails at end");
        } else {
            printf("  (the step finished before its export) sync_file failure skipped\n");
            TEST_ASSERT(vk_model_forward_end(gm, gl) == 0, "sync_file step end");
        }
        TEST_ASSERT(vk_model_forward(gm, &seq[p], &p, &slot, &want, 1, gl) == 0,
                    "the step after a failed sync_file step runs");
    }
#endif
    /* Parts 8 and 9 upload the model again: free this copy first. */
    vk_model_free(gm);
    if (same) {
        part10_mixed_runs(vk, &M, tp, toks, seq);
        part23_extras(vk, &M, tp, seq);
        part8_kv16(vk, &M, tp, toks);
        part13_kv8(vk, &M, tp, toks);
        part14_yarn(vk, &M, tp, toks);
        part17_window_sinks(vk, &M, tp, toks);
        part23_granite_nope_softcap(vk, &M, tp, toks);
        part19_kv_io(vk, &M, tp, toks);
        part9_batch_invariance(&M);
        part15_moe_boundary(&M);
        part12_drafts(&M);
        part12b_wide_drafts(&M, 0);
        part12b_wide_drafts(&M, 1);
        part16_gqa_ctx(vk, &M);
        part23_paged(vk, &M);
        part23b_kv_split(&M);
        part23c_paged_swa(vk, &M);
        part18_submit_cuts(vk, &M);
        part20_recurrent_slots(vk, &M, tp);
        part21_draft_undo(vk, &M);
        part23_taps(vk, &M, tp);
        part22_qsa_sparse(vk, &M, tp);
    }

    free(gl);
    cpu_weights_free(&M);
    loaded_model_free(&M);
    threadpool_destroy(tp);
    vk_close(vk);
    VK_SUMMARY();
#endif
}
