/*
 * tests/test_cu_model.c: the CUDA forward pass (davros-cuda.so's cu_model)
 * against the CPU one (2026-11-21). Needs a CUDA build (make CUDA=1), an
 * NVIDIA GPU and a model (DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf);
 * skipped otherwise. DAVROS_CU_DEVICE=n picks a device.
 *
 * The CPU reference runs F32 activations for Q8_0 (tn_q8_0_f32_activations),
 * the Q8_0 the GPU converts Q4_0..Q5_1 and Q2_K..Q5_K to (dv_to_q8_0), and
 * Q4_K and Q6_K projections dequantized to F32 (its K-quant kernels round
 * activations to 8 bits; the GPU does not), and a MoE model's routed experts
 * dequantized to F32 (its fused expert executor rounds them so too), and rounds
 * each position it stores in its KV cache to F16, as the GPU's cache holds it.
 * Checked:
 *   1. single rows (GEMV), positions 0..7: every logit within
 *      KV16_MAX_DIFF of the CPU's range, same argmax;
 *   2. an 8-row prefill (cuBLAS, f16 inputs) of another slot: its last
 *      row against the CPU at position 7;
 *   3. 16 greedy tokens: the same ids (a near tie within the single-row
 *      bound continues from the CPU's id); decode steps replay a CUDA graph,
 *      and a replayed step has the bits of one launched directly;
 *   4. a 24-row step wanting every row's logits (the gather);
 *   5. a long context (300 positions in 32-row steps, then one row, which
 *      takes split attention) against the CPU;
 *   6. the model as two parts (layers split in half, hidden rows between
 *      them): the bits of the one-part model;
 *   7. the step's completion goes to the host as a bounded wait
 *      (DvHost.wait_offload), which the host runs off the device thread;
 *   8. Q8_0, Q4_K and Q6_K on 8-bit activations, one scale per 32 (the
 *      default for GEMV steps): within twice the distance from the F32
 *      reference that the same rounding gives the CPU's F32 kernels;
 *   9. batch invariance as far as cu_model_same_kernel_rows says (16
 *      rows on the 8-bit integer GEMVs, 8 on F16, 7 where cuBLAS takes
 *      8): a row's logits in S-row steps have the bits of its logits in
 *      1-row steps, and the Q8_0 GEMV on int8 tensor cores has the bits
 *      of the dp4a one;
 *  9b. a decode row's logits whatever else is in its steps (prompt chunks
 *      of 1 to 64 rows, other decode rows), and a prompt's in one step or
 *      in chunks among decode rows: the same bits (row 5-147);
 *  9d. greedy rows' ids from the device (want 2): sample_argmax of the
 *      same rows' logits, the other rows' logits unchanged (row 5-193);
 *  9c. Q8_0, Q4_K and Q6_K projections on the integer GEMVs: the layers
 *      without the classifier keep a 1-row step's kernels up to 16 rows,
 *      and 16-row steps have the bits of 1-row steps (row 5-187);
 *  10. a device limited to 16 KiB of shared memory per block, which the
 *      tensor-core prompt attention does not fit: prompts fall back to
 *      the one-row attention kernel;
 *  11. the F16 rounding of cuBLAS inputs saturates at +-65504;
 *  12. cu_model_fixed_bytes (DvBackendOps.part_fixed_bytes, the context
 *      sizing of a device list) plus the KV, for a part without its F16
 *      copies (DAVROS_CU_F16_COPIES_MB=0), for the whole model and for
 *      each half: it covers the part's allocations and the drop in the
 *      device's free memory (cudaMemGetInfo) over the part's creation,
 *      and is within 3 granules of that drop; the arena holds exactly
 *      the pieces the count placed;
 *  13. tensor parallel (cu_tp_*): the model over 2 ranks, and 3 where its
 *      KV heads allow, each rank on its own opening (stream) of the device
 *      or, alternating, of DAVROS_CU_DEVICE2=n (one GPU still runs the
 *      all-reduce through host memory), against the one-part model on the
 *      same 16 greedy steps: every step's logits within KV16_MAX_DIFF of
 *      the one-part model's range (the partial sums add in another order)
 *      and the same ids; an 8-row prefill within GEMM_MAX_REL; a replayed
 *      graph and a direct launch give the same bits; after the prefill
 *      and each decode step every rank's residual x has rank 0's bits
 *      (cu_tp_test_same_x); each rank's cu_tp_fixed_bytes plus its KV
 *      covers its allocations (and with every rank on one GPU, the
 *      ranks' counts the drop in free memory, as in part 12); a step with
 *      one rank missing fails (its waits give up) and the next step
 *      gets the same bits as before it;
 *  14. With a MoE model (DAVROS_TEST_MODEL=Qwen3-0.9B-A0.6B Q4_K_M, which
 *      the module takes only as the MoE split) in place of 1-13: the
 *      part with every routed-expert layer's FFN on the host
 *      (cu_model_create_split) is counted by cu_model_fixed_bytes with its
 *      host layers, which have no FFN projections (no device needed); with
 *      a device the part is made without F16 copies, its count plus the
 *      KV covers it as in part 12, and 8 single rows through its segments
 *      (the host's own experts, engine/host_ffn) call the host once per
 *      host layer, the median row's logits within SPLIT_MAX_REL of the
 *      CPU's;
 *  15. a prompt cut into chunks of S rows (part 9's bound) and into chunks
 *      of 1, 2, .., S rows: its last row's logits and the next decode
 *      row's have the same bits;
 *  16. the 8-bit KV cache (--kv-type i8): no further from the F32 cache
 *      than the CPU's own 8-bit cache, a prompt step within KV8_STEP_L2
 *      of one-row steps, 17/32 of the F16 cache's bytes;
 *  17. without F16 copies, a K-quant model's 8-row steps run cu_kq_gemm
 *      and may grow to the device's cu_kq_gemm rows (cu_dev_kq_rows,
 *      CU_KQ_MAX_ROWS unless DAVROS_CU_KQ_ROWS; same_kernel_rows of a part
 *      without the classifier): those and 8-row steps give the same rows,
 *      within GEMM_MAX_REL of a part with copies (cuBLAS); trellis models
 *      too (cu_tr_gemm);
 *  19. a K-quant model made with every F16 copy and with none: 8, 16, 24
 *      and 32-row steps give the same hidden rows, so a weight's kernel
 *      does not depend on whether its copy fit;
 *  18. with a MoE model, after part 14: the model on the device alone, its
 *      routed experts on the expert kernels: the count covers the part,
 *      single rows near the CPU's, S-row steps (same_kernel_rows) the bits
 *      of 1-row ones, and a 24-row prompt step (the experts on tensor cores,
 *      cu_moe_gemm) within GEMM_MAX_REL of one-row steps.
 *  20. with a MoE model the device runs (row 5-223): the MoE split's part
 *      with every MoE layer's FFN on the host and its prompt steps
 *      streamed from 16 rows (DvHostFfn.stream_rows): its count plus the
 *      KV covers it (the set's buffer and the experts' scratch), a 24-row
 *      prompt step calls the host for none of its layers and gives the
 *      bits of the same step on part 18's all-device part (the same
 *      kernels on the same expert layout), and a 1-row step calls the
 *      host once per host layer.
 *  22. with a Qwen4 model whose indexer budget a 90-token prompt passes:
 *      the sparse attention's logits against the CPU's, and the device's
 *      picks (top_k cells and the tail, ascending);
 *  21. with a recurrent model (Qwen3.5's Gated DeltaNet: cu_q35_conv's
 *      history, cu_q35_delta's state): four slots interleaved, slot 0 a
 *      prompt in 5-row chunks beside one-row steps of slots 1-3, then
 *      slot 2 a new sequence at position 0 on its old state: each slot's
 *      last logits within GEMM_MAX_REL of its tokens alone on the CPU;
 *  23. with a recurrent model, the draft undo (cu_model_seq_arm,
 *      seq_settle; row 5-260): slot 0's decode row and drafts in one
 *      step, settled to keep some; the next step's logits equal a slot
 *      fed only the kept rows, with graphs on and off; a settle with no
 *      snapshot fails, and a MoE split part refuses the undo.
 *  24. with a Qwen4 or Gemma 4 model, parts of 5 and 6 rows (row 5-272):
 *      their steps run, and give a part of 8 rows' logits bit for bit;
 *  25. a draft's hidden rows (cu_model_set_taps, end_taps; rows 3-113,
 *      5-265): a step's taps are the CPU forward's of the same rows (a MoE
 *      model's median row, as part 18), graphs on and off; none set, none
 *      kept;
 *  26. with a MoE model the host runs whose shared experts are Q8_0 (row
 *      5-305): those shared experts on the GPU with the host's bits
 *      (DvHostFfn.shared_used), logits equal to the host-only split's.
 * Parts 1-6 run F32 activations (cu_model_set_q8_activations(0)), so they
 * compare kernels at the CPU reference's precision.
 */
#include "test_harness.h"
#include "backend/backend.h"
#include "backend/nt_copy.h"
#include "backend/q4k_x8.h"
#include "backend/to_q8_0.h"
#include "cli/model_load.h"
#include "cli/timer.h"
#include "core/f16.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/lora.h"
#include "core/run_state.h"
#include "kv_cache/sliding_window.h"
#include "speculative/spec_scratch.h"
#include "transformer/dflash.h"
#include "engine/host_ffn.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"
#include "transformer/gemma4.h"
#include "transformer/gemma3n.h"
#include "transformer/nemotron_h.h"
#include "transformer/qwen4.h"
#include "transformer/steering.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(DAVROS_HAS_CUDA)
#include <time.h>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif
#endif

#if defined(DAVROS_HAS_CUDA)
#include "cuda/cu_compat.h"
#include "cuda/cu_kernels.h"
#include "sampling/sampling.h"
#include "cuda/cu_model.h"

/* ASan's protected shadow gap overlaps the address range the CUDA driver
 * maps; with it, cudaGetDeviceCount fails with out of memory (a known
 * ASan/CUDA conflict). The test binary is built with ASan (make test). */
const char *__asan_default_options(void);
const char *__asan_default_options(void) { return "protect_shadow_gap=0"; }

/* Bound on max |GPU - CPU| over a step's logits, as a fraction of the
 * CPU's logit range, for single-row (GEMV) steps with the F16 cache
 * mirrored on the CPU: accumulation order only. The Vulkan module's bound
 * (test_vk_model part 8), which has the same arithmetic. */
#define KV16_MAX_DIFF 2e-3
/* Tensor parallel on an 8-bit cache against the one-part 8-bit model: the
 * codes amplify the all-reduce's rounding, by about as much as the cache's
 * own error. So decode is bounded by KV8_TP_OWN times the one part's
 * largest diff from an F16-cache part (tp_kv16_ref) on the same steps, plus
 * KV16_MAX_DIFF. T4, 16 steps, TP x2 against the cache's own error:
 * SmolLM2-1.7B Q3_K_M 2.00e-2 against 1.98e-2, Q4_K_M 7.76e-3 against
 * 1.86e-2, SmolLM2-135M Q8_0 9.75e-3 against 8.20e-3 (at most 1.19x). A
 * rank whose attention scale is 10% off reaches 3.78e-2 on the Q4_K_M,
 * which 2x would pass. The 8-row prefill's relative L2 has a fixed bound
 * (at most 2.19e-2, on the Q3_K_M). */
#define KV8_TP_OWN 1.5
#define KV8_TP_MAX_REL 3e-2
/* The F16-cache part kv8's tensor parallel check measures the 8-bit
 * cache's own error against (set around kv8 by main). */
static CuModel *tp_kv16_ref;
/* Relative L2 bound for steps on cuBLAS (activations rounded to F16 on
 * the way in, as test_vk_model's cooperative-matrix steps). */
#define GEMM_MAX_REL 1e-2
/* Relative L2 bound on the median row of the MoE split against the CPU.
 * The split runs the GPU's attention and the CPU's experts. On
 * Qwen3-0.9B-A0.6B (RTX 3070 Ti) a row at position 0 is within 3e-3 of
 * the CPU, later rows 4e-2 to 6e-2 (median 5.0e-2): the GPU's attention
 * over several positions. Vulkan's whole model sits as far from the CPU
 * on that model, so it is not the split's. A row handed over wrong or the
 * wrong layer's FFN puts the median above 2. */
#define SPLIT_MAX_REL 1e-1

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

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

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double rel_l2(const float *a, const float *b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
    return sqrt(num / (den > 0 ? den : 1));
}

static float round_f16(float f) {
    int e;
    if (f == 0.0f || !isfinite(f)) return f;
    (void)frexpf(f, &e);
    if (e < -13) e = -13;
    float r = ldexpf(nearbyintf(ldexpf(f, 11 - e)), e - 11);
    return fabsf(r) > 65504.0f ? copysignf(INFINITY, f) : r;
}

/* The CPU cache's entries at pos to F16 (when the CPU keeps the plain F32
 * cache of KV_CACHE_IDX; a Qwen3 with its own head width does not). */
static void cpu_kv_to_f16(RunState *s, const Config *cfg, int pos) {
    /* Qwen3.5's full-attention layers' cache (q35_key_cache[l], NULL for a
     * linear layer): [kv head][pos][q35_head_dim]. */
    if (s->q35_key_cache && s->q35_value_cache) {
        const size_t hd = (size_t)s->q35_head_dim;
        for (int l = 0; l < cfg->n_layers; l++)
            for (int h = 0; s->q35_key_cache[l] && h < cfg->n_kv_heads; h++) {
                const size_t o = ((size_t)h * (size_t)s->max_seq_len + (size_t)pos) * hd;
                for (size_t d = 0; d < hd; d++) {
                    s->q35_key_cache[l][o + d] = round_f16(s->q35_key_cache[l][o + d]);
                    s->q35_value_cache[l][o + d] = round_f16(s->q35_value_cache[l][o + d]);
                }
            }
        return;
    }
    /* The wide-head attention's cache (Qwen3; qwen3moe_attention.c's q3_k): [kv head][pos][hd]
     * per layer, hd its own (run_state's qwen3moe_head_dim, or Gemma 4's sliding layers'
     * qwen3moe_head_dim_swa). */
    if (s->qwen3moe_key_cache && s->qwen3moe_value_cache) {
        for (int l = 0; l < cfg->n_layers; l++)
            for (int h = 0; config_kv_source(cfg, l) == l && h < config_layer_kv_heads(cfg, l);
                 h++) {   /* a Gemma 4 layer reading an earlier layer's KV has none */
                const size_t hd = (size_t)config_layer_head_dim(cfg, s->qwen3moe_head_dim,
                                                                s->qwen3moe_head_dim_swa, l);
                const size_t o = ((size_t)h * (size_t)s->max_seq_len + (size_t)pos) * hd;
                for (size_t d = 0; d < hd; d++) {
                    s->qwen3moe_key_cache[l][o + d] = round_f16(s->qwen3moe_key_cache[l][o + d]);
                    s->qwen3moe_value_cache[l][o + d] =
                        round_f16(s->qwen3moe_value_cache[l][o + d]);
                }
            }
    }
    if (!s->key_cache || !s->value_cache) return;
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

/* The CPU reference weights: the model's own, but K-quant projections and
 * routed experts dequantized to F32 (see the header). R's arrays are freed
 * at exit. */
static TransformerWeights R;

/* One projection set's reference copy (cpu_weights): *fs and *ts become
 * new per-layer arrays holding the model's own weights (layer l's ns[l]
 * inputs by ds[l] rows), except that the types the upload converts to
 * Q8_0 are that Q8_0 and Q4_K / Q6_K are dequantized to F32. Layers
 * without the projection (NULL: no attn_v, a linear layer's wq) stay NULL. */
static void ref_matrices(tn_i8 ***fs, int **ts, int L, const int *ns, const int *ds) {
    tn_i8 **src = *fs;
    const int *st = *ts;
    *fs = (tn_i8 **)calloc((size_t)L, sizeof(tn_i8 *));
    *ts = (int *)calloc((size_t)L, sizeof(int));
    for (int l = 0; l < L; l++) {
        const int n = ns[l], d = ds[l];
        size_t e = (size_t)n * d;
        (*fs)[l] = src[l];
        (*ts)[l] = st[l];
        if (!src[l]) continue;
        const int conv = dv_q8_0_source_type(st[l]);
        if (conv >= 0) {
            /* The Q8_0 the GPU gets (dv_to_q8_0), on the CPU's F32-
             * activation Q8_0 kernel: the same weights on both sides. */
            unsigned char *q = (unsigned char *)malloc(e / 32 * 34);
            TEST_ASSERT(q && dv_to_q8_0(q, src[l], conv, n, d, gguf_dequant) == 0,
                        "convert to Q8_0");
            (*fs)[l] = (tn_i8 *)q;
            (*ts)[l] = WEIGHT_TYPE_Q8_0;
            continue;
        }
        if (st[l] != WEIGHT_TYPE_Q4K && st[l] != WEIGHT_TYPE_Q4K_X8 && st[l] != WEIGHT_TYPE_Q6K)
            continue;
        float *f = (float *)malloc(e * sizeof(float));
        if (st[l] == WEIGHT_TYPE_Q6K) gguf_dequant_q6_k(f, src[l], e);
        else if (st[l] == WEIGHT_TYPE_Q4K) gguf_dequant_q4_k(f, src[l], e);
        else {
            unsigned char *q = (unsigned char *)malloc(e / 256 * 144);
            dv_q4k_unpack_x8(q, (const unsigned char *)src[l], n, d);
            gguf_dequant_q4_k(f, q, e);
            free(q);
        }
        (*fs)[l] = (tn_i8 *)f;
        (*ts)[l] = WEIGHT_TYPE_F32;
    }
}

static int converted_type(int t) {
    return t == WEIGHT_TYPE_Q4K || t == WEIGHT_TYPE_Q4K_X8 || t == WEIGHT_TYPE_Q6K ||
           dv_q8_0_source_type(t) >= 0;
}

/* R's routed experts as F32 copies, their types GGUF_TYPE_F32, as test_vk_model's
 * cpu_weights makes them: the CPU's fused executor dots Q8_0, Q5 and K-quant experts on
 * 8-bit activations, while the device's parts run them on F32 ones once a test turns
 * q8_act off (moe_split's and moe_device's rows), so a reference that kept the file's
 * experts would measure the activations' rounding. The copies take 4 bytes a weight. */
static void experts_to_f32(LoadedModel *M) {
    const TransformerWeights *w = &M->weights;
    const MoEConfig *mc = &M->moe_config;
    const int L = M->config.n_layers, ne = mc->num_experts;
    const size_t e = (size_t)M->config.dim * mc->expert_hidden_dim;
    tn_i8 ****es[3] = { &R.moe_w1, &R.moe_w3, &R.moe_w2 };
    tn_i8 ***src[3] = { w->moe_w1, w->moe_w3, w->moe_w2 };
    const int *st[3] = { w->expert_w13_quant_per_layer, w->expert_w13_quant_per_layer,
                         w->expert_w2_quant_per_layer };
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        *es[i] = (tn_i8 ***)calloc((size_t)L, sizeof(tn_i8 **));
        ok = ok && *es[i];
        for (int l = 0; *es[i] && l < L; l++) {
            /* DeepSeek's leading dense layers have no experts. */
            if (!src[i][l] || !moe_layer_is_moe(mc, l)) continue;
            (*es[i])[l] = (tn_i8 **)calloc((size_t)ne, sizeof(tn_i8 *));
            ok = ok && (*es[i])[l];
            for (int x = 0; (*es[i])[l] && x < ne; x++) {
                float *f = (float *)malloc(e * sizeof(float));
                ok = ok && f && gguf_dequant(f, src[i][l][x], st[i][l], e) == 0;
                (*es[i])[l][x] = (tn_i8 *)f;
            }
        }
    }
    TEST_ASSERT(ok, "the F32 reference experts");
    R.expert_w13_quant_per_layer = (int *)calloc((size_t)L, sizeof(int));   /* F32 == 0 */
    R.expert_w2_quant_per_layer = (int *)calloc((size_t)L, sizeof(int));
    R.expert_w13_quant_type = R.expert_w2_quant_type = GGUF_TYPE_F32;
}

/* Why the CPU reference has no F32 experts (experts_to_f32 did not fit the host's free
 * memory), or NULL: then the parts that compare a MoE model's rows against the CPU skip
 * with it, and their rounding of 8-bit expert activations does not pass for a device
 * error (GigaChat3.1-10B Q8_0's copies take 37.7 GB; a 16 GB host OOM-killed
 * test_vk_model's). */
static char g_no_f32_experts[160];

static int cpu_ref_skips(const char *what) {
    if (!g_no_f32_experts[0]) return 0;
    printf("  (%s) %s skipped\n", g_no_f32_experts, what);
    return 1;
}

/* Whether experts_to_f32's copies fit: their bytes and half again (the host's own
 * copy of the model, the KV, the device's staging) within the free memory. */
static int f32_experts_fit(const LoadedModel *M) {
    const MoEConfig *mc = &M->moe_config;
    int moe_layers = 0;
    for (int l = 0; l < M->config.n_layers; l++) moe_layers += moe_layer_is_moe(mc, l);
    const double need = 3.0 * 4.0 * (double)M->config.dim * mc->expert_hidden_dim *
                        mc->num_experts * moe_layers;
    const double fr = (double)tn_get_free_ram();
    if (fr < 0 || need * 1.5 <= fr) return 1;
    snprintf(g_no_f32_experts, sizeof(g_no_f32_experts),
             "the F32 reference experts take %.1f GB, %.1f GB free", need / 1e9, fr / 1e9);
    return 0;
}

/* LFM2 (row 5-271): the CPU runs the hybrid stack (w->nemo), not R's per-layer arrays, so
 * R gets its own copy of the stack reading R's reference forms (test_vk_model's lfm2_ref):
 * R's arrays (the loader's views) for attention and the FFNs, and reference forms of their
 * own for the short convolutions' in_proj and out_proj. The test keeps the copies. */
static void lfm2_ref(const TransformerWeights *w, int dim) {
    static NemotronHWeights rn;
    const NemotronHWeights *nw = w->nemo;
    const int L = nw->n_layers;
    rn = *nw;
    rn.layers = (NemoLayer *)malloc((size_t)L * sizeof(NemoLayer));
    tn_i8 **mat[2] = { (tn_i8 **)calloc((size_t)L, sizeof(tn_i8 *)),
                       (tn_i8 **)calloc((size_t)L, sizeof(tn_i8 *)) };
    int *ty[2] = { (int *)calloc((size_t)L, sizeof(int)), (int *)calloc((size_t)L, sizeof(int)) };
    int *ns = (int *)calloc((size_t)L, sizeof(int)), *ds = (int *)calloc((size_t)L, sizeof(int));
    TEST_ASSERT(rn.layers && mat[0] && mat[1] && ty[0] && ty[1] && ns && ds,
                "the LFM2 reference stack");
    if (!rn.layers || !mat[0] || !mat[1] || !ty[0] || !ty[1] || !ns || !ds) return;
    memcpy(rn.layers, nw->layers, (size_t)L * sizeof(NemoLayer));
    for (int l = 0; l < L; l++) {
        const NemoShortConv *C = &nw->layers[l].conv;
        if (nw->layers[l].kind != NEMO_SHORTCONV) continue;
        mat[0][l] = (tn_i8 *)C->in_proj; ty[0][l] = C->in_type;
        mat[1][l] = (tn_i8 *)C->out_proj; ty[1][l] = C->out_type;
    }
    for (int k = 0; k < 2; k++) {
        for (int l = 0; l < L; l++) { ns[l] = dim; ds[l] = k ? dim : 3 * dim; }
        ref_matrices(&mat[k], &ty[k], L, ns, ds);
    }
    for (int l = 0; l < L; l++) {
        NemoLayer *Y = &rn.layers[l];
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
    free(ns);
    free(ds);
    R.nemo = &rn;
}

static const TransformerWeights *cpu_weights(LoadedModel *M) {
    static int built;
    TransformerWeights *w = &M->weights;
    if (built) return built > 0 ? &R : w;
    built = -1;
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    int L = c->n_layers, dim = c->dim, hid = c->hidden_dim;
    /* A Qwen3 or Qwen3.5 with its own head width (cu_model.c's head_width()); Qwen3.5's
     * wq gives [Q | gate], twice the query width. */
    const int q35 = mc->has_linear_attn;
    int hd = (mc->has_qk_norm || q35) && mc->attn_head_dim > 0 ? mc->attn_head_dim
                                                               : dim / c->n_heads;
    int kq = 0;
    for (int l = 0; l < L; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l], w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        for (int i = 0; i < 7; i++) kq |= converted_type(t[i]);
        for (int k = 0; q35 && k < 5; k++) kq |= converted_type(w->q35_ssm_type[k][l]);
        if (c->ple_dim > 0 && w->g4)   /* Gemma 4's per-layer embedding tail */
            kq |= converted_type(w->g4->gate_type[l]) || converted_type(w->g4->proj_type[l]);
        if (moe_layer_is_sconv(mc, l))   /* LFM2's short convolutions */
            kq |= converted_type(w->nemo->layers[l].conv.in_type) ||
                  converted_type(w->nemo->layers[l].conv.out_type);
    }
    if (c->ple_dim > 0 && w->g4) kq |= converted_type(w->g4->model_proj_type[0]);
    const int moe = mc->is_moe && w->has_expert_quant && w->expert_w13_quant_per_layer &&
                    w->expert_w2_quant_per_layer;
    for (int l = 0; moe && l < L; l++)
        kq |= w->expert_w13_quant_per_layer[l] != GGUF_TYPE_F32 ||
              w->expert_w2_quant_per_layer[l] != GGUF_TYPE_F32;
    if (!kq) return w;
    R = *w;
    if (moe && f32_experts_fit(M)) experts_to_f32(M);
    tn_i8 ***fs[7] = { &R.wq, &R.wk, &R.wv, &R.wo, &R.w1, &R.w2, &R.w3 };
    int **ts[7] = { &R.wq_type, &R.wk_type, &R.wv_type, &R.wo_type, &R.w1_type, &R.w2_type, &R.w3_type };
    for (int i = 0; i < 7; i++) {
        int *ns = (int *)calloc((size_t)L, sizeof(int));
        int *ds = (int *)calloc((size_t)L, sizeof(int));
        for (int l = 0; l < L; l++) {
            /* Gemma 4: each layer's own head width and KV heads (cu_model.c's layer_hd). */
            const int lhd = config_layer_head_dim(c, hd, mc->attn_head_dim_swa, l);
            const int qd = lhd * c->n_heads, kvd = lhd * config_layer_kv_heads(c, l);
            const int lh = w->ffn_dim ? w->ffn_dim[l] : hid;   /* Gemma 4 E2B's differ */
            /* MLA's wo reads every head's v_head_dim outputs (mla_attention.c). */
            const int wo_n = mc->has_mla ? c->n_heads * mc->v_head_dim : qd;
            const int n7[7] = { dim, dim, dim, wo_n, dim, lh, dim };
            const int d7[7] = { q35 ? 2 * qd : qd, kvd, kvd, dim, lh, dim, lh };
            ns[l] = n7[i];
            ds[l] = d7[i];
        }
        ref_matrices(fs[i], ts[i], L, ns, ds);
        free(ns);
        free(ds);
    }
    if (c->ple_dim > 0 && w->g4) {
        /* Gemma 4's per-layer embeddings: the tail's inp_gate and proj, and the model-wide
         * projection, in the GPU's forms, in R's copy of the Gemma 4 tables (as
         * test_vk_model's). */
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
        /* The Gated DeltaNet layers' projections (cu_model.c's upload_linear). */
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
    /* A K-quant head becomes a BF16 table on both sides (the CPU's K-quant
     * head rounds activations to 8 bits; F16 holds a BF16 table exactly),
     * so the comparison measures the projections, as test_vk_model's. */
    if (w->wcls_raw && (w->wcls_raw_type == GGUF_TYPE_Q4_K || w->wcls_raw_type == GGUF_TYPE_Q6_K)) {
        size_t e = (size_t)c->vocab_size * dim;
        float *f = (float *)malloc(e * sizeof(float));
        if (w->wcls_raw_type == GGUF_TYPE_Q6_K) gguf_dequant_q6_k(f, w->wcls_raw, e);
        else gguf_dequant_q4_k(f, w->wcls_raw, e);
        tn_u16 *bf = (tn_u16 *)malloc(e * sizeof(tn_u16));
        for (size_t i = 0; i < e; i++) {
            uint32_t u;
            memcpy(&u, &f[i], 4);
            bf[i] = (tn_u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        free(f);
        w->wcls_raw = NULL;
        w->wcls = bf;
        R.wcls_raw = NULL;
        R.wcls = bf;
    }
    if (mc->sconv_layers) lfm2_ref(w, dim);
    built = 1;
    printf("  (K-quant projections: the CPU reference runs them dequantized to F32)\n");
    return &R;
}

/* cpu_step() on the reference weights w. */
static const float *cpu_step_with(LoadedModel *M, ThreadPool *tp, const TransformerWeights *w,
                                  int tok, int pos) {
    const float *l = transformer_forward(tok, pos, &M->config, w, M->state, &M->moe_config, tp);
    cpu_kv_to_f16(M->state, &M->config, pos);
    return l;
}

static const float *cpu_step(LoadedModel *M, ThreadPool *tp, int tok, int pos) {
    return cpu_step_with(M, tp, cpu_weights(M), tok, pos);
}

/* cpu_weights' set with the model's own routed experts: the MoE split's reference,
 * whose host layers run the CPU's experts as the server does (8-bit activations),
 * not the device's F32-activation ones. */
static const TransformerWeights *cpu_weights_host_experts(LoadedModel *M) {
    static TransformerWeights RH;
    static int built;
    const TransformerWeights *w = &M->weights, *r = cpu_weights(M);
    if (r == w) return w;
    if (!built) {
        built = 1;
        RH = *r;
        RH.moe_w1 = w->moe_w1;
        RH.moe_w3 = w->moe_w3;
        RH.moe_w2 = w->moe_w2;
        RH.expert_w13_quant_per_layer = w->expert_w13_quant_per_layer;
        RH.expert_w2_quant_per_layer = w->expert_w2_quant_per_layer;
        RH.expert_w13_quant_type = w->expert_w13_quant_type;
        RH.expert_w2_quant_type = w->expert_w2_quant_type;
    }
    return &RH;
}

/* Whether the device has room for another copy of gm's weights (parts 6,
 * 8 and 9 make one beside gm); prints why not. A 7B model on an 8 GB card
 * does not. */
static int room_for_copy(const CuModel *gm, const char *what) {
    size_t weights, copies, want, fr = 0, tot = 0;
    cu_model_memory(gm, &weights, &copies, &want);
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > weights + weights / 8) return 1;
    printf("  (%.2f GB free, the weights take %.2f GB) %s skipped\n", (double)fr / 1e9, (double)weights / 1e9,
           what);
    return 0;
}

static int fwd(CuModel *g, const int *tk, const int *ps, const int *sl, const unsigned char *wt, int n, float *out) {
    DvStep s = { n, tk, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
    return cu_model_forward(g, &s, out);
}

/* The KV export through every layer's own shape (row 5-221, 2026-12-12): slot 0 steps the 8
 * prompt tokens one at a time; cu_model_kv_read's F16 rows (per position, per layer, K then
 * V of that layer's heads x width) equal the CPU's F32 cache of the same tokens within F16's
 * rounding and the GPU-CPU distance. Then they go into slot 1 with cu_model_kv_write, and a
 * step at position 8 there gives slot 0's logits. */
static void kv_io_check(CuDev *d, LoadedModel *M, ThreadPool *tp, const int *toks) {
    enum { P = 8 };
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    char err[256] = "";
    if (mc->has_linear_attn || mc->has_mla || mc->sconv_layers) {
        /* A recurrent state is not a per-position quantity (cu_model_kv_info); MLA's one
         * latent row a position (K = V) has no export form yet. */
        CuModel *g = cu_model_create(d, c, &M->weights, mc, 0, c->n_layers, 2, 64, P, err,
                                     sizeof(err));
        int q8 = 0;
        size_t bpp = 0;
        TEST_ASSERT(g && cu_model_kv_info(g, &q8, &bpp) == -1,
                    "kv_io: a recurrent model's part has no KV export");
        cu_model_free(g);
        return;
    }
    CuModel *g = cu_model_create(d, c, &M->weights, mc, 0, c->n_layers, 2, 64, P, err,
                                 sizeof(err));
    int q8 = 1;
    size_t bpp = 0;
    TEST_ASSERT(g && cu_model_kv_info(g, &q8, &bpp) == 0, "kv_io: a part and its KV shape");
    if (g) cu_model_set_q8_activations(g, 0);   /* the CPU reference's F32 activations */
    if (!g || q8) {
        if (g) printf("  (8-bit KV) kv_io comparison skipped\n");
        cu_model_free(g);
        return;
    }
    const int V = c->vocab_size, L = c->n_layers;
    float *a = (float *)malloc((size_t)V * 4), *b = (float *)malloc((size_t)V * 4);
    uint16_t *dev = (uint16_t *)malloc((size_t)P * bpp);
    int ok = a && b && dev;
    for (int p = 0; ok && p < P; p++) {
        int s0 = 0;
        unsigned char w1 = 1;
        ok = fwd(g, &toks[p], &p, &s0, &w1, 1, a) == 0;
    }
    ok = ok && cu_model_kv_read(g, 0, 0, P, dev) == 0;
    TEST_ASSERT(ok, "kv_io: steps and kv_read");
    M->state->current_pos = 0;
    for (int p = 0; ok && p < P; p++)
        (void)transformer_forward(toks[p], p, c, cpu_weights(M), M->state, mc, tp);
    const int wide = mc->has_qk_norm && M->state->qwen3moe_key_cache;
    const int hd0 = wide ? mc->attn_head_dim : c->dim / c->n_heads;
    size_t at = 0;
    double d2 = 0, c2 = 0;
    for (int p = 0; ok && p < P && (wide || M->state->key_cache); p++)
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
                    for (int e = 0; e < hd; e++) {
                        const double x = tn_f16_to_f32(dev[at + e]);
                        d2 += (x - src[e]) * (x - src[e]);
                        c2 += (double)src[e] * src[e];
                    }
                }
        }
    /* The part's attention reads its F16 cache through every layer while the CPU's reads F32,
     * so the rows drift apart by the layer (SmolLM2's 30: 2% at worst); a row out of place is
     * a relative L2 near 1. */
    const double e = c2 > 0 ? sqrt(d2 / c2) : 1.0;
    printf("  kv_read: %zu bytes a position, %zu halves laid out, relative L2 %.2e vs the CPU's "
           "cache\n", bpp, at / P, e);
    TEST_ASSERT(ok && at == (size_t)P * bpp / 2,
                "kv_read: every layer's own heads x width, K then V, fill a position");
    TEST_ASSERT(ok && e < 1e-2, "kv_read: each layer's rows equal the CPU's cache");
    int t8 = argmax(a, V), p8 = P, s0 = 0, s1 = 1;
    unsigned char w1 = 1;
    ok = ok && cu_model_kv_write(g, 1, 0, P, dev) == 0 && fwd(g, &t8, &p8, &s0, &w1, 1, a) == 0 &&
         fwd(g, &t8, &p8, &s1, &w1, 1, b) == 0;
    TEST_ASSERT(ok && memcmp(a, b, (size_t)V * 4) == 0,
                "kv_write: a slot written with another's KV steps with its bits");
    free(a); free(b); free(dev);
    cu_model_free(g);
}

/* Part 9b's steps: up to MIX_ROWS rows, appended a slot's run at a time. */
#define MIX_ROWS 96
typedef struct {
    int n, tk[MIX_ROWS], ps[MIX_ROWS], sl[MIX_ROWS];
    unsigned char wt[MIX_ROWS];
} MixStep;

/* Appends slot's positions [p0, p0 + count) to s, the last row wanting
 * logits when want is set. A row's token follows from its position and
 * slot / 2: slots 2k and 2k + 1 hold the same tokens.
 * Returns the index of the appended run's wanted row among the step's
 * wanted rows (its logits' row), or -1. */
static int mix_add(MixStep *s, int slot, int p0, int count, int want) {
    int at = 0;
    for (int i = 0; i < s->n; i++) at += s->wt[i];
    for (int i = 0; i < count && s->n < MIX_ROWS; i++, s->n++) {
        s->tk[s->n] = 1 + (37 * (p0 + i) + 101 * (slot / 2)) % 1000;
        s->ps[s->n] = p0 + i;
        s->sl[s->n] = slot;
        s->wt[s->n] = want && i == count - 1;
    }
    return want && count > 0 ? at : -1;
}

/* Part 6: layers [0, L/2) and [L/2, L) as two parts, hidden rows handed
 * from one to the other, against the whole model (gm) on the same steps:
 * the same kernels on the same inputs, so the same bits. */
static void two_parts(CuDev *d, LoadedModel *M, CuModel *gm, const int *seq) {
    char err[256] = "";
    int L = M->config.n_layers, h = L / 2, V = M->config.vocab_size, dim = M->config.dim;
    if (M->config.ple_dim > 0) {
        /* Gemma 4's per-layer embeddings come from the tokens: the second part is refused. */
        CuModel *b = cu_model_create(d, &M->config, &M->weights, &M->moe_config, h, L, 1, 64,
                                     16, err, sizeof(err));
        TEST_ASSERT(b == NULL && strstr(err, "per-layer embeddings") != NULL,
                    "two parts: a per-layer-embedding model's part past layer 0 is refused");
        cu_model_free(b);
        (void)gm; (void)seq;
        return;
    }
    CuModel *a = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, h, 1, 64, 16, err, sizeof(err));
    CuModel *b = a ? cu_model_create(d, &M->config, &M->weights, &M->moe_config, h, L, 1, 64, 16, err, sizeof(err)) : NULL;
    cu_model_set_q8_activations(a, 0);
    cu_model_set_q8_activations(b, 0);
    TEST_ASSERT(a && b, "two parts created");
    if (!a || !b) printf("  second part: %s\n", err);
    float *hid = (float *)malloc((size_t)16 * dim * sizeof(float));
    float *l2 = (float *)malloc((size_t)V * sizeof(float)), *l1 = (float *)malloc((size_t)V * sizeof(float));
    int same = a && b;
    int ps[16], sl[16], sl1[16];
    unsigned char wt[16] = { 0 };
    for (int i = 0; i < 16; i++) { ps[i] = i; sl[i] = 0; sl1[i] = 1; }
    wt[15] = 1;
    if (same) {
        /* every part gets the step's want mask */
        DvStep s1 = { 16, seq, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
        TEST_ASSERT(cu_model_forward(a, &s1, hid) == 0, "first part's step");
        DvStep s2 = { 16, NULL, hid, ps, sl, wt, NULL, NULL, NULL, NULL };
        TEST_ASSERT(cu_model_forward(b, &s2, l2) == 0, "second part's step");
        TEST_ASSERT(fwd(gm, seq, ps, sl1, wt, 16, l1) == 0, "whole-model step");
        same = memcmp(l1, l2, (size_t)V * sizeof(float)) == 0;
        printf("  two parts (layers 0-%d, %d-%d): max |diff| %.2e of the range against one part\n", h - 1, h,
               L - 1, max_diff(l2, l1, V));
    }
    TEST_ASSERT(same, "two parts: the bits of the one-part model");
    free(hid); free(l1); free(l2);
    cu_model_free(b);
    cu_model_free(a);
}

/* Device memory free now, after the device finished its work. */
static size_t free_now(void) {
    size_t fr = 0, tot = 0;
    cudaDeviceSynchronize();
    return cudaMemGetInfo(&fr, &tot) == cudaSuccess ? fr : 0;
}

/* The granules a part's count may sit above what the device lost to it:
 * each KV allocation's rounding and the dequant scratch's, which the count
 * takes at their worst. An F16 cache has 2 KV allocations, an 8-bit one 4
 * (K, V and their scales; DAVROS_CU_KV=q8 in part 16). */
/* The granules a part's count may lie above what the device lost to it: 3
 * (5 with 8-bit KV, whose scales are two more allocations), plus 2 for
 * Qwen4's indexer keys (g_qsa_grains, set by main for such a model), plus
 * one for each of the part's own allocations under a granule (small),
 * which the count and held charge a whole granule but the driver may place
 * in a page it has mapped already (tiny models' KV, a small wtmp). */
static int g_qsa_grains;
static int count_grains(int small) {
    const char *e = getenv("DAVROS_CU_KV");
    return (e && strcmp(e, "q8") == 0 ? 5 : 3) + g_qsa_grains + small;
}

/* The count the CLI sizes a part by (fixed + KV) against what the part
 * holds (held: its allocations at their granule cost) and what the
 * device lost to it (fell: the drop in free memory over its creation).
 * The count covers both; it is at most count_grains() granules above what
 * fell, and the arena has no byte the count did not place. */
static void check_part_bytes(const char *what, size_t want, size_t held, size_t fell,
                             size_t unused, int small) {
    const size_t grain = (size_t)2 << 20;
    const int grains = count_grains(small);
    printf("  %s: counted %zu, held %zu, free memory fell %zu (%+lld against the count; %d "
           "allocations under a granule)\n", what, want, held, fell,
           (long long)fell - (long long)want, small);
    TEST_ASSERT(unused == 0,
                "the part's arena is the count's size: no piece left out or counted twice");
    TEST_ASSERT(held <= want, "part_fixed_bytes + KV covers the part's allocations");
    TEST_ASSERT(fell <= want, "part_fixed_bytes + KV covers what the device lost to the part");
    TEST_ASSERT(want - fell <= (size_t)grains * grain,
                "part_fixed_bytes + KV is within its granules of what the device lost");
}

/* Part 12: a part's device bytes without copies against the count the
 * CLI sizes the context by. */
static void fixed_bytes(CuDev *d, const LoadedModel *M) {
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    int L = M->config.n_layers, h = L / 2;
    const int r0[3] = { 0, 0, h }, r1[3] = { L, h, L };
    for (int k = 0; k < 3; k++) {
        char err[256] = "", what[64];
        const size_t f0 = free_now();
        CuModel *p = cu_model_create(d, &M->config, &M->weights, &M->moe_config, r0[k], r1[k], 2,
                                     320, 24, err, sizeof(err));
        const size_t f1 = free_now();
        /* Gemma 4's per-layer embeddings come from the tokens: no part past layer 0. */
        if (M->config.ple_dim > 0 && r0[k] > 0) {
            TEST_ASSERT(p == NULL && strstr(err, "per-layer embeddings") != NULL,
                        "a per-layer-embedding model's part past layer 0 is refused");
            cu_model_free(p);
            continue;
        }
        TEST_ASSERT(p != NULL, "a part without F16 copies");
        if (!p) { printf("  %s\n", err); continue; }
        const MoEConfig *mc = &M->moe_config;
        size_t want = cu_model_fixed_bytes(&M->config, &M->weights, mc, r0[k], r1[k], 2, 320,
                                           24, NULL);
        want += (size_t)2 * 320 * cu_model_kv_bytes_per_pos(&M->config, mc, r0[k], r1[k]);
        snprintf(what, sizeof(what), "layers %d-%d", r0[k], r1[k] - 1);
        check_part_bytes(what, want, cu_model_device_bytes(p), f0 > f1 ? f0 - f1 : 0,
                         cu_model_arena_unused(p), cu_model_small_allocs(p));
        cu_model_free(p);
    }
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
}

/* Part 13: the model as a tensor-parallel group of n ranks, each on a
 * device of its own opening (a stream each) of CUDA device i0 or i1
 * (alternating; i0 -1: rank r on device r), against gm, the one-part
 * model, on the same steps. */
static void tp_invariance(CuTp *g, const int *seq, int V, int n);
static int near_tie(const float *cl, int V, int a, int b);
static void tensor_parallel(int i0, int i1, LoadedModel *M, CuModel *gm, const int *seq, int n,
                            int nccl) {
    char err[256] = "";
    int L = M->config.n_layers, V = M->config.vocab_size;
    const char *why = cu_tp_supported(&M->config, &M->weights, &M->moe_config, n);
    if (why) {
        printf("  (tensor parallel over %d: %s) skipped\n", n, why);
        /* Every type the module runs slices but trellis: a model that runs
         * here is refused only for its shape or its trellis weights. */
        TEST_ASSERT(!strstr(why, "weight type"),
                    "tensor parallel: every projection type the module runs slices");
        return;
    }
    setenv("CUDA_LAUNCH_BLOCKING", "1", 1);
    why = cu_tp_supported(&M->config, &M->weights, &M->moe_config, n);
    unsetenv("CUDA_LAUNCH_BLOCKING");
    TEST_ASSERT(why && strstr(why, "CUDA_LAUNCH_BLOCKING"),
                "tensor parallel: refused with serialized launches");
    CuDev *dv[CU_TP_MAX] = { NULL };
    int opened = 1;
    for (int r = 0; r < n; r++)
        opened &= (dv[r] = cu_dev_open(i0 < 0 ? r : r % 2 ? i1 : i0, err, sizeof(err))) != NULL;
    TEST_ASSERT(opened, "tensor parallel: a device opening per rank");
    if (!opened) {
        printf("  %s\n", err);
        for (int r = 0; r < n; r++) cu_dev_close(dv[r]);
        return;
    }
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);   /* the byte count below is without copies */
    const size_t f0 = i0 >= 0 && i0 == i1 ? free_now() : 0;
    CuTp *g = cu_tp_create(dv, n, &M->config, &M->weights, &M->moe_config, 0, L, 2, 320, 16, err,
                           sizeof(err));
    const size_t f1 = i0 >= 0 && i0 == i1 ? free_now() : 0;
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    TEST_ASSERT(g != NULL, "a tensor-parallel group");
    if (!g) {
        printf("  %s\n", err);
        for (int r = 0; r < n; r++) cu_dev_close(dv[r]);
        return;
    }
    /* Each rank's count covers what it holds; with every rank on one GPU
     * the group's drop in free memory is checked against the sum (the
     * mapped all-reduce buffers are host memory). */
    size_t want_all = 0, held_all = 0, unused_all = 0;
    int small_all = 0;   /* the ranks' allocations under a granule */
    for (int r = 0; r < n; r++) {
        const MoEConfig *mc = &M->moe_config;
        size_t want = cu_tp_fixed_bytes(&M->config, &M->weights, mc, 0, L, 320, 16, r, n);
        want += (size_t)2 * 320 * cu_tp_kv_bytes_per_pos(&M->config, mc, 0, L, r, n);
        TEST_ASSERT(cu_tp_device_bytes(g, r) <= want,
                    "tensor parallel: cu_tp_fixed_bytes + KV covers the rank");
        TEST_ASSERT(cu_model_arena_unused(cu_tp_rank(g, r)) == 0,
                    "tensor parallel: the rank's arena is its count");
        want_all += want;
        held_all += cu_tp_device_bytes(g, r);
        unused_all += cu_model_arena_unused(cu_tp_rank(g, r));
        small_all += cu_model_small_allocs(cu_tp_rank(g, r));
        cu_model_set_q8_activations(cu_tp_rank(g, r), 0);
    }
    /* The classifier split by vocabulary: rank 0 holds about 1/n of the
     * head, so its bytes sit within a head's share of the other ranks'. */
    {
        const MoEConfig *mc = &M->moe_config;
        size_t b0 = cu_tp_fixed_bytes(&M->config, &M->weights, mc, 0, L, 320, 16, 0, n);
        size_t b1 = cu_tp_fixed_bytes(&M->config, &M->weights, mc, 0, L, 320, 16, 1, n);
        size_t cls = (size_t)M->config.vocab_size * (size_t)M->config.dim;   /* >= its bytes */
        printf("  tensor parallel x%d: rank 0 %.1f MB, rank 1 %.1f MB (the head %.1f MB whole)\n",
               n, b0 / 1e6, b1 / 1e6, cls / 1e6);
        TEST_ASSERT(b0 < b1 + cls / (size_t)n + ((size_t)8 << 20),
                    "tensor parallel: rank 0 holds a vocabulary share of the head, not all of it");
    }
    if (i0 >= 0 && i0 == i1) {
        char what[64];
        snprintf(what, sizeof(what), "tensor parallel x%d, every rank", n);
        const size_t fell = f0 > f1 ? f0 - f1 : 0;
        printf("  %s: counted %zu, held %zu, free memory fell %zu (%+lld against the count)\n",
               what, want_all, held_all, fell, (long long)fell - (long long)want_all);
        TEST_ASSERT(fell <= want_all &&
                        want_all - fell <=
                            ((size_t)n * (size_t)count_grains(0) + (size_t)small_all) *
                                ((size_t)2 << 20) &&
                        unused_all == 0,
                    "tensor parallel: the ranks' counts cover what the device lost, within "
                    "their granules a rank");
    }
    printf("  tensor parallel x%d: the all-reduce through %s\n", n,
           cu_tp_nccl(g) ? "NCCL" : "mapped host memory");
    TEST_ASSERT(!nccl || cu_tp_nccl(g) || !getenv("DAVROS_TEST_NCCL"),
                "tensor parallel: NCCL in use where the test asks for it");
    const int nccl_v = cu_tp_nccl(g);
    if (nccl && !cu_tp_nccl(g)) {
        printf("  (no libnccl.so.2) tensor parallel through NCCL skipped\n");
        cu_tp_free(g);
        for (int r = 0; r < n; r++) cu_dev_close(dv[r]);
        return;
    }
    float *a = (float *)malloc((size_t)8 * V * sizeof(float)),
          *b = (float *)malloc((size_t)8 * V * sizeof(float));
    double worst = 0;
    int same = 1;
    /* 8-row prefill of slot 1, then 16 single rows of the same tokens. */
    int ps[8], sl[8];
    unsigned char wt[8];
    for (int i = 0; i < 8; i++) { ps[i] = i; sl[i] = 1; wt[i] = i == 7; }
    DvStep s8 = { 8, seq, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
    TEST_ASSERT(cu_tp_forward(g, &s8, a) == 0 && fwd(gm, seq, ps, sl, wt, 8, b) == 0,
                "tensor parallel: prefill");
    double ep = rel_l2(a, b, V);
    printf("  tensor parallel x%d: 8-row prefill relative L2 %.2e against one part\n", n, ep);
    /* On an 8-bit cache, the F16-cache part runs the same steps beside gm:
     * gm's largest diff from it is the cache's own error, which bounds TP. */
    CuModel *ref = cu_model_kv_q8(gm) ? tp_kv16_ref : NULL;
    float *c = ref && !cu_model_kv_q8(ref) ? (float *)malloc((size_t)8 * V * sizeof(float)) : NULL;
    TEST_ASSERT(!cu_model_kv_q8(gm) || (c && fwd(ref, seq, ps, sl, wt, 8, c) == 0),
                "tensor parallel: an F16-cache part beside the 8-bit one");
    if (c) {
        /* TP and the one part each round their own 8-bit cache, so they are held to the
         * F16-cache part, as decode is below, rather than to each other (row 1-52). */
        const double own_p = rel_l2(b, c, V), ec = rel_l2(a, c, V);
        const double bp = fmin(fmax(GEMM_MAX_REL, KV8_TP_OWN * own_p), KV8_TP_MAX_REL);
        printf("  tensor parallel x%d: 8-row prefill relative L2 %.2e against the F16-cache "
               "part, one part's %.2e (bound %.2e)\n", n, ec, own_p, bp);
        TEST_ASSERT(ec < bp && argmax(a, V) == argmax(c, V),
                    "tensor parallel: prefill matches one part");
    } else {
        TEST_ASSERT(ep < GEMM_MAX_REL && argmax(a, V) == argmax(b, V),
                    "tensor parallel: prefill matches one part");
    }
    TEST_ASSERT(cu_tp_test_same_x(g, 8),
                "tensor parallel: after the prefill every rank's x has rank 0's bits");
    double own = 0;
    int xsame = 1;
    for (int p = 8; p < 24; p++) {
        int slot = 1, tk = seq[p];
        unsigned char want = 1;
        DvStep s1 = { 1, &tk, NULL, &p, &slot, &want, NULL, NULL, NULL, NULL };
        TEST_ASSERT(cu_tp_forward(g, &s1, a) == 0 && fwd(gm, &tk, &p, &slot, &want, 1, b) == 0,
                    "tensor parallel: decode step");
        double e = max_diff(a, b, V);
        if (e > worst) worst = e;
        if (c) {
            TEST_ASSERT(fwd(ref, &tk, &p, &slot, &want, 1, c) == 0,
                        "tensor parallel: F16-cache decode step");
            const double o = max_diff(b, c, V);
            if (o > own) own = o;
        }
        /* Each rounds its own 8-bit cache: a near tie in the one part's logits
         * may go either way (SmolLM2-135M Q8_0 on an L4, position 21: a gap
         * of 5.8e-4 of the range). */
        const int ta = argmax(a, V), tb = argmax(b, V);
        if (ta != tb && near_tie(b, V, tb, ta))
            printf("  tensor parallel x%d: near tie at position %d: TP %d, one part %d\n", n, p,
                   ta, tb);
        else
            same &= ta == tb;
        xsame &= cu_tp_test_same_x(g, 1);
    }
    printf("  tensor parallel x%d: 16 decode steps, max |logit diff| %.2e of the range, argmax %s, "
           "ranks' x %s\n",
           n, worst, same ? "same" : "differs", xsame ? "bitwise equal" : "DIFFER");
    TEST_ASSERT(xsame, "tensor parallel: after every decode step every rank's x has rank 0's bits");
    const double bound = c ? KV8_TP_OWN * own + KV16_MAX_DIFF : KV16_MAX_DIFF;
    if (c) printf("  tensor parallel x%d: the 8-bit cache's own error %.2e (bound %.2e)\n", n, own,
                  bound);
    free(c);
    TEST_ASSERT(worst <= bound && same, "tensor parallel: decode within its bound, same ids");
    /* Position 23 again: replayed (every rank's graph), then direct. */
    int p = 23, slot = 1, tk = seq[23];
    unsigned char want = 1;
    DvStep s1 = { 1, &tk, NULL, &p, &slot, &want, NULL, NULL, NULL, NULL };
    unsigned long long rep, cap;
    cu_model_graph_stats(cu_tp_rank(g, n - 1), &rep, &cap);
    TEST_ASSERT(rep >= 10, "tensor parallel: decode steps replay every rank's graph");
    TEST_ASSERT(cu_tp_forward(g, &s1, a) == 0, "tensor parallel: replayed step");
    for (int r = 0; r < n; r++) cu_model_set_graphs(cu_tp_rank(g, r), 0);
    TEST_ASSERT(cu_tp_forward(g, &s1, b) == 0, "tensor parallel: direct step");
    TEST_ASSERT(memcmp(a, b, (size_t)V * sizeof(float)) == 0,
                "tensor parallel: replayed and direct: same logits");
    /* A rank that queues nothing for a step: the others' waits give up
     * (0.2 s budget, direct launches), the step fails, and the next one
     * gets position 23's bits again. Under NCCL (review F2) the step's
     * deadline aborts the comms and the group goes on through mapped host
     * memory, which sums in another order: there the next step is checked
     * within tensor parallel's bound. */
    if (nccl && cu_tp_nccl(g)) {
        /* Review w8-place-3, F15: a healthy step longer than the budget
         * passes (the budget counts from the first rank to leave the step,
         * and a late rank holds every rank in it), with NCCL kept. */
        cu_tp_test_fault(g, -1, 2.0);
        cu_tp_test_slow(g, n - 1, 3.0);
        int64_t t0 = timer_now_us();
        TEST_ASSERT(cu_tp_forward(g, &s1, a) == 0 && cu_tp_nccl(g) &&
                        memcmp(a, b, (size_t)V * sizeof(float)) == 0,
                    "tensor parallel (NCCL): a slow healthy step past the budget passes");
        double took = (double)(timer_now_us() - t0) * 1e-6;
        printf("  tensor parallel x%d (NCCL): a step with a rank 3 s late took %.3f s "
               "(budget 2 s); NCCL %s\n", n, took, cu_tp_nccl(g) ? "still on" : "aborted");
        TEST_ASSERT(took >= 2.9, "tensor parallel (NCCL): the late rank held the step");
        cu_tp_test_fault(g, n - 1, 2.0);
        t0 = timer_now_us();
        TEST_ASSERT(cu_tp_forward(g, &s1, a) != 0,
                    "tensor parallel (NCCL): a step with a rank missing fails");
        took = (double)(timer_now_us() - t0) * 1e-6;
        printf("  tensor parallel x%d (NCCL): the step with a rank missing failed after %.3f s "
               "(budget 2 s); NCCL now %s\n", n, took, cu_tp_nccl(g) ? "still on" : "aborted");
        TEST_ASSERT(took >= 1.9 && took < 30.0 && !cu_tp_nccl(g),
                    "tensor parallel (NCCL): the deadline aborts NCCL instead of hanging");
        TEST_ASSERT(cu_tp_forward(g, &s1, a) == 0 && max_diff(a, b, V) <= bound &&
                        argmax(a, V) == argmax(b, V),
                    "tensor parallel (NCCL): the group goes on through mapped host memory");
    }
    if (n == 2 && !nccl) {
        cu_tp_test_fault(g, 1, 0.2);
        const int64_t t0 = timer_now_us();
        TEST_ASSERT(cu_tp_forward(g, &s1, a) != 0,
                    "tensor parallel: a step with a rank missing fails");
        double took = (double)(timer_now_us() - t0) * 1e-6;
        printf("  tensor parallel x%d: the step with a rank missing failed after %.3f s (budget "
               "0.2 s)\n",
               n, took);
        TEST_ASSERT(took >= 0.19 && took < 5.0,
                    "tensor parallel: the waits give up after their wall-clock budget");
        TEST_ASSERT(cu_tp_forward(g, &s1, a) == 0 && memcmp(a, b, (size_t)V * sizeof(float)) == 0,
                    "tensor parallel: the step after a failed one gets the same logits");
    }
    free(a);
    free(b);
    cu_tp_free(g);
    /* Batch invariance on a group of its own on the same devices, made once
     * g is freed: with every rank on one 8 GB card, two groups beside gm do
     * not fit (5-137). It is checked on the all-reduce g started with, which
     * the fault checks above may have turned off in g. */
    {
        CuTp *gi = cu_tp_create(dv, n, &M->config, &M->weights, &M->moe_config, 0, L, 2, 320, 16,
                                err, sizeof(err));
        TEST_ASSERT(gi != NULL && cu_tp_nccl(gi) == nccl_v,
                    "tensor parallel: a second group on the same all-reduce");
        if (gi) tp_invariance(gi, seq, V, n);
        else printf("  %s\n", err);
        cu_tp_free(gi);
    }
    for (int r = 0; r < n; r++) cu_dev_close(dv[r]);
}

/* Part 13 at a long context (row 1-135): two ranks, one a GPU (d's and
 * DAVROS_CU_DEVICE2's), against one part on d, at decode rows whose
 * attention reads block TPL_BLOCK of the KV block table. A rank reads its
 * own table for its own heads, so a wrong entry in one rank's table moves
 * only that rank's share of the heads: the other ranks' heads can carry a
 * reply (tests/e2e_long_context.sh keeps its answer with rank 0's entry
 * 128 off by one), and only the logits show it. Block TPL_BLOCK holds 16
 * token ids the prompt has nowhere else and the decode rows feed them
 * again, so what the model reads there decides its next token. The prompt
 * goes in steps of at most same_kernel_rows rows (the GEMVs of a one-row
 * step: the KV carries no cuBLAS rounding). With one GPU it is skipped. */
#define TPL_BLOCK 128
/* Bound on the largest |group - one part| over the decode rows' logits, as
 * a fraction of the one part's logit range. Two T4s, the same value in
 * three runs: SmolLM2-135M Q8_0 1.52e-3, F16 8.80e-4, Qwen2.5-0.5B Q8_0
 * 7.83e-4. With entry TPL_BLOCK of one rank's table off by one in decode
 * steps: rank 0 (one of SmolLM2-135M's 3 KV heads) 7.69e-1 and 7.76e-1,
 * rank 1 9.88e-1 and 9.90e-1; Qwen2.5-0.5B (2 KV heads, one a rank) 3.91e-1
 * and 7.27e-1. The bound is the geometric mean of the largest clean value
 * and the least planted one: 16 times the one, a 16th of the other. The
 * same entry wrong in both ranks and in the one part passes (5.99e-4,
 * 1.30e-3: both sides read the same wrong rows); tests/e2e_long_context.sh
 * sees that one. */
#define TPL_MAX_DIFF 2.4e-2
static void tp_long_context(CuDev *d, LoadedModel *M, const CuModel *gm) {
    enum { CTX = (TPL_BLOCK + 1) * CU_KV_BS, DEC = CU_KV_BS, ROWS = 16 };
    const char *dv2 = getenv("DAVROS_CU_DEVICE2");
    const int i0 = cu_dev_index(d), i1 = dv2 ? atoi(dv2) : i0;
    const int L = M->config.n_layers, V = M->config.vocab_size;
    const char *why = cu_tp_supported(&M->config, &M->weights, &M->moe_config, 2);
    if (i0 == i1) why = "one device (DAVROS_CU_DEVICE2 names the second)";
    else if (!why && M->config.seq_len < CTX + DEC) why = "the model's context is shorter";
    else if (!why && V <= 2000 + 97 * DEC) why = "the vocabulary is smaller than the test's ids";
    if (why) {
        printf("  (tensor parallel at a long context: %s) skipped\n", why);
        return;
    }
    /* The one part is a whole copy of the weights beside gm and rank 0 (room_for_copy
     * reads the current device, which part 13 may have left on another). */
    cudaSetDevice(i0);
    if (!room_for_copy(gm, "tensor parallel at a long context")) return;
    /* The group on the mapped-host all-reduce (as part 13's first runs), and one part. */
    char err[256] = "";
    CuDev *dv[2] = { cu_dev_open(i0, err, sizeof(err)), cu_dev_open(i1, err, sizeof(err)) };
    setenv("DAVROS_NCCL", "0", 1);
    CuTp *g = dv[0] && dv[1] ? cu_tp_create(dv, 2, &M->config, &M->weights, &M->moe_config, 0, L,
                                            1, CTX + DEC, ROWS, err, sizeof(err)) : NULL;
    unsetenv("DAVROS_NCCL");
    CuModel *one = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, L, 1, CTX + DEC,
                                   ROWS, err, sizeof(err));
    float *a = (float *)malloc((size_t)V * sizeof(float)),
          *b = (float *)malloc((size_t)V * sizeof(float));
    int ok = g && one && a && b;
    TEST_ASSERT(ok, "tensor parallel at a long context: two ranks and one part");
    if (!ok) printf("  %s\n", err);
    int S = ok ? cu_tp_same_kernel_rows(g, 1) : 1, tk[ROWS], ps[ROWS], sl[ROWS] = { 0 };
    unsigned char wt[ROWS] = { 0 };
    if (ok && S > cu_model_same_kernel_rows(one, 1)) S = cu_model_same_kernel_rows(one, 1);
    if (S > ROWS) S = ROWS;
    if (S < 1) S = 1;
    for (int r = 0; ok && r < 2; r++) cu_model_set_q8_activations(cu_tp_rank(g, r), 0);
    if (ok) cu_model_set_q8_activations(one, 0);
    /* The prompt: CTX rows, none wanting logits; its last block is TPL_BLOCK. */
    for (int p = 0; ok && p < CTX; p += S) {
        const int n = CTX - p < S ? CTX - p : S;
        for (int i = 0; i < n; i++) {
            ps[i] = p + i;
            tk[i] = ps[i] / CU_KV_BS == TPL_BLOCK ? 2000 + 97 * (ps[i] % CU_KV_BS)
                                                  : 1 + (53 * ps[i]) % 1000;
        }
        DvStep st = { n, tk, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
        ok = cu_tp_forward(g, &st, NULL) == 0 && !cu_tp_step_failed(g) &&
             cu_model_forward(one, &st, NULL) == 0 && !cu_model_step_failed(one);
    }
    /* The decode rows: block TPL_BLOCK's tokens again, one row a step. */
    double worst = 0;
    for (int j = 0; ok && j < DEC; j++) {
        int t = 2000 + 97 * j, p = CTX + j, slot = 0;
        unsigned char w1 = 1;
        DvStep st = { 1, &t, NULL, &p, &slot, &w1, NULL, NULL, NULL, NULL };
        ok = cu_tp_forward(g, &st, a) == 0 && cu_model_forward(one, &st, b) == 0;
        double e = max_diff(a, b, V);
        if (!isfinite(rel_l2(a, b, V))) e = INFINITY;   /* max_diff passes over a NaN */
        if (e > worst) worst = e;
    }
    printf("  tensor parallel x2 at a long context, cuda:%d (%s) + cuda:%d (%s): %d decode steps "
           "from position %d, max |logit diff| %.2e of the range against one part (bound %.1e)\n",
           i0, dv[0] ? cu_dev_name(dv[0]) : "", i1, dv[1] ? cu_dev_name(dv[1]) : "", DEC, CTX,
           worst, TPL_MAX_DIFF);
    TEST_ASSERT(ok, "tensor parallel at a long context: the prompt and the decode steps");
    TEST_ASSERT(ok && worst <= TPL_MAX_DIFF,
                "tensor parallel at a long context: each rank's block table gives one part's "
                "logits");
    free(a);
    free(b);
    cu_model_free(one);
    cu_tp_free(g);
    for (int r = 0; r < 2; r++) cu_dev_close(dv[r]);
}

/* Part 7's begin as DvBackendOps.begin, so dv_part_begin takes the step's
 * wait from cu_model_begin as the engine's device thread does. */
static int part7_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    return cu_model_begin((CuModel *)(void *)p, s, fence_fd);
}

/* The first 8 tokens of a fixed English sentence in the model's own
 * tokenizer, BOS first where the model adds one, as test_vk_model's
 * prompt_tokens. Ids written for one vocabulary are junk in another: on
 * Gemma 3, SmolLM2's ids carry the F16 cache's rounding through 26 layers
 * to 3.7e-3 of the logit range against 8e-5 on the sentence's own ids
 * (llvmpipe, per-layer probe, 2026-12-10). Returns 0, or -1 when the
 * tokenizer does not load or gives fewer than 8 tokens. */
static int prompt_tokens(LoadedModel *M, int toks[8]) {
    static const char text[] = "The capital of France is Paris, and the capital of Italy is Rome.";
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

/* Parts 1 and 7: single rows against the CPU; one step's wait taken by the
 * host (DvHost.wait_offload) and run as the engine's waiter runs it. */
static int single_rows(CuModel *gm, LoadedModel *M, ThreadPool *tp, const int *toks, float *gl) {
    int V = M->config.vocab_size, same_top = 1;
    double worst = 0;
    M->state->current_pos = 0;
    for (int p = 0; p < 8; p++) {
        int slot = 0;
        unsigned char want = 1;
        if (p == 0) {
            DvStep s = { 1, &toks[0], NULL, &p, &slot, &want, NULL, NULL, NULL, NULL };
            DvBackendOps ops;
            memset(&ops, 0, sizeof(ops));
            ops.begin = part7_begin;
            DvFence f;
            TEST_ASSERT(dv_part_begin(&ops, (DvPart *)(void *)gm, &s, &f) == 0 && f.fn && f.fd < 0,
                        "begin hands the host the step's wait");
            /* A wait of no time returns at once, done or not yet. */
            int r0 = f.fn ? f.fn(f.arg, 0) : -1;
            TEST_ASSERT(r0 == 0 || r0 == 1, "a wait of 0 ns returns at once");
            TEST_ASSERT(dv_fence_wait_any(&f, 60000) == 0, "the host's wait sees the step done");
            const float *o = cu_model_end(gm);
            TEST_ASSERT(o != NULL, "end returns the logits");
            if (o) memcpy(gl, o, (size_t)V * sizeof(float));
        } else {
            TEST_ASSERT(fwd(gm, &toks[p], &p, &slot, &want, 1, gl) == 0, "gpu step");
        }
        const float *cl = cpu_step(M, tp, toks[p], p);
        double e = max_diff(gl, cl, V);
        if (e > worst) worst = e;
        if (argmax(gl, V) != argmax(cl, V)) same_top = 0;
    }
    printf("  single rows: max |logit diff| %.2e of the range (bound %.0e), argmax %s\n", worst, KV16_MAX_DIFF,
           same_top ? "same" : "differs");
    TEST_ASSERT(worst <= KV16_MAX_DIFF, "single-row logits within KV16_MAX_DIFF of the CPU");
    TEST_ASSERT(same_top, "single-row argmax matches the CPU at every position");
    return same_top;
}

/* The CPU's logits of its argmax a and the GPU's pick b differ by less
 * than the single-row bound of the range: a tie the bound allows either
 * way (qwen2.5-0.5b q4_0: a 4e-4 gap at position 12). */
static int near_tie(const float *cl, int V, int a, int b) {
    float lo = cl[0], hi = cl[0];
    for (int i = 1; i < V; i++) { if (cl[i] < lo) lo = cl[i]; if (cl[i] > hi) hi = cl[i]; }
    return (double)cl[a] - cl[b] <= KV16_MAX_DIFF * (hi > lo ? hi - lo : 1);
}

/* Part 3: greedy decode from position 8 on slot 0, then the graph checks.
 * A near tie continues both from the CPU's id. Returns whether the ids
 * matched; seq gets the 24 tokens. */
static int greedy(CuModel *gm, LoadedModel *M, ThreadPool *tp, const int *toks, int *seq, float *gl) {
    int V = M->config.vocab_size, gt = argmax(M->state->logits, V), ct = gt, same = 1;
    memcpy(seq, toks, 8 * sizeof(int));
    for (int p = 8; p < 24; p++) {
        int slot = 0;
        unsigned char want = 1;
        seq[p] = gt;
        TEST_ASSERT(fwd(gm, &gt, &p, &slot, &want, 1, gl) == 0, "gpu decode");
        const float *c2 = cpu_step(M, tp, ct, p);
        gt = argmax(gl, V);
        ct = argmax(c2, V);
        if (gt != ct && near_tie(c2, V, ct, gt)) {
            printf("  near tie at position %d: gpu %d cpu %d (CPU logits %.6f / %.6f); both go on with %d\n", p,
                   gt, ct, c2[ct], c2[gt], ct);
            gt = ct;
        }
        if (gt != ct) { same = 0; printf("  diverged at position %d: gpu %d cpu %d\n", p, gt, ct); break; }
    }
    TEST_ASSERT(same, "greedy decode: same 16 tokens on the GPU and the CPU");
    unsigned long long rep, cap;
    cu_model_graph_stats(gm, &rep, &cap);
    printf("  " CU_API " graphs: %llu replays, %llu captures\n", rep, cap);
    TEST_ASSERT(rep >= 10, "decode steps replay a captured graph");
    /* Position 23 again, replayed, then launched directly: same bits (the
     * KV entry is rewritten with the same values both times). A recurrent
     * model (Qwen3.5) advances its state at every step of a position, so
     * the step it repeats is slot 1's first: a position-0 row starts from a
     * zero state each time. */
    const int recur = moe_is_recurrent(&M->moe_config);
    int p = recur ? 0 : 23, slot = recur ? 1 : 0, tk = seq[p];
    unsigned char want = 1;
    float *a = (float *)malloc((size_t)V * sizeof(float)), *b = (float *)malloc((size_t)V * sizeof(float));
    TEST_ASSERT(fwd(gm, &tk, &p, &slot, &want, 1, a) == 0, "replayed step");
    cu_model_set_graphs(gm, 0);
    TEST_ASSERT(fwd(gm, &tk, &p, &slot, &want, 1, b) == 0, "direct step");
    cu_model_set_graphs(gm, 1);
    TEST_ASSERT(memcmp(a, b, (size_t)V * sizeof(float)) == 0, "a replayed graph and a direct launch: same logits");
    /* Replayed steps through the host's wait, as the engine runs them: each
     * queues one host function after the graph, which runs once. */
    DvBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.begin = part7_begin;
    unsigned q0, r0, q1, r1;
    unsigned long long rep0, rep1;
    cu_model_graph_stats(gm, &rep0, &cap);
    cu_model_wait_stats(gm, &q0, &r0);
    int waited = 1;
    for (int k = 0; k < 8; k++) {
        DvStep s = { 1, &tk, NULL, &p, &slot, &want, NULL, NULL, NULL, NULL };
        DvFence f;
        waited &= dv_part_begin(&ops, (DvPart *)(void *)gm, &s, &f) == 0 && f.fn != NULL;
        waited &= dv_fence_wait_any(&f, 60000) == 0;
        waited &= cu_model_end(gm) != NULL;
    }
    cu_model_graph_stats(gm, &rep1, &cap);
    cu_model_wait_stats(gm, &q1, &r1);
    TEST_ASSERT(waited, "graph steps through the host's wait");
    TEST_ASSERT(rep1 - rep0 == 8, "the 8 steps replayed a graph");
    TEST_ASSERT(q1 - q0 == 8 && r1 == q1, "one host function per replayed step, none captured");
    free(a); free(b);
    return same;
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

/* A tn_imatrix_hook that rounds a projection's input in place as the GPU
 * does: 8-bit codes, one scale per 32. The rows belong to the pass's
 * scratch, which the caller owns, so writing through the const is allowed;
 * an input that two projections share rounds to itself the second time.
 * Routed experts would escape it (the hook sees their inputs after the
 * dots), but a MoE file does not reach part 8. */
static void round_input(const tn_i8 *w, const float *x, int n, int n_tokens) {
    float *v = (float *)(uintptr_t)x;
    (void)w;
    for (float *e = v + (size_t)n * n_tokens; v < e; v += 32) {
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
        for (int i = 0; amax > 0 && i < 32; i++)
            v[i] = nearbyintf(v[i] * (127.0f / amax)) * (amax / 127.0f);
    }
}

/* Part 8: 8-bit activations, as test_vk_model part 7. Rounding
 * activations to 8 bits moves logits by a few percent, and the rounding
 * of one element flips with the last bit of its input, so the GPU and a
 * CPU pass with the same rounding (round_input; the CPU's own K-quant
 * paths take a scale per 256) drift apart; both are scored against the
 * CPU's F32 activations instead: the GPU's mean KL divergence must be
 * within twice the CPU's, and most argmaxes the same. */
static void q8_activations(CuDev *d, LoadedModel *M, ThreadPool *tp, const int *seq) {
    char err[256] = "";
    int V = M->config.vocab_size;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, M->config.n_layers, 1, 64, 1, err,
                                 sizeof(err));
    float *ref = (float *)malloc((size_t)24 * V * sizeof(float)), *gl = (float *)malloc((size_t)V * sizeof(float));
    TEST_ASSERT(g && ref && gl, "upload the model (8-bit activations)");
    if (!g || !ref || !gl) { free(ref); free(gl); cu_model_free(g); return; }
    M->state->current_pos = 0;
    for (int p = 0; p < 24; p++) memcpy(ref + (size_t)p * V, cpu_step(M, tp, seq[p], p), (size_t)V * sizeof(float));
    double kl_cpu = 0, kl_gpu = 0;
    int agree_cpu = 0, agree_gpu = 0;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    int ok = spec_batch_scratch_alloc(&sb, &M->config, 1) == TN_OK;
    tn_q8_0_f32_activations = 0;   /* a Q8_0 head, which the hook does not see */
    tn_imatrix_hook = round_input;
    M->state->current_pos = 0;
    for (int p = 0; ok && p < 24; p++) {
        ok = transformer_forward_multi(&seq[p], &p, &M->state, 1, &M->config, cpu_weights(M), &sb,
                                       &M->moe_config, tp, gl) == TN_OK;
        cpu_kv_to_f16(M->state, &M->config, p);
        kl_cpu += kl_div(ref + (size_t)p * V, gl, V) / 24;
        agree_cpu += argmax(gl, V) == argmax(ref + (size_t)p * V, V);
    }
    tn_imatrix_hook = NULL;
    tn_q8_0_f32_activations = 1;
    spec_batch_scratch_free(&sb);
    TEST_ASSERT(ok, "the CPU pass on rounded activations");
    for (int p = 0; p < 24; p++) {
        int slot = 0;
        unsigned char want = 1;
        TEST_ASSERT(fwd(g, &seq[p], &p, &slot, &want, 1, gl) == 0, "gpu 8-bit step");
        kl_gpu += kl_div(ref + (size_t)p * V, gl, V) / 24;
        agree_gpu += argmax(gl, V) == argmax(ref + (size_t)p * V, V);
    }
    printf("  8-bit activations vs F32: GPU mean KL %.2e nats, argmax %d/24; the CPU with the same "
           "rounding %.2e, %d/24\n", kl_gpu, agree_gpu, kl_cpu, agree_cpu);
    if (M->config.ple_dim > 0)
        /* The embeddings' projections read the residual itself, which round_input then
         * rounds and the GPU does not. */
        printf("  (per-layer embeddings) the bound on the GPU's KL divergence skipped\n");
    else
        TEST_ASSERT(kl_gpu <= 2 * kl_cpu + 1e-4,
                    "8-bit activations: GPU within 2x the KL divergence of the CPU so rounded");
    TEST_ASSERT(agree_gpu >= 18, "8-bit activations: GPU argmax matches F32 at 18 of 24 positions or more");
    free(ref); free(gl);
    cu_model_free(g);
}

/* Every projection runs as Q8_0 (stored so, or converted at upload), and
 * so does the classifier. */
static int all_q8(const TransformerWeights *w, int n_layers) {
    if (!w->wcls_raw || w->wcls_raw_type != GGUF_TYPE_Q8_0) return 0;
    for (int l = 0; l < n_layers; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l], w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        for (int i = 0; i < 7; i++)
            if (t[i] != WEIGHT_TYPE_Q8_0 && t[i] != WEIGHT_TYPE_Q8_0_R16 &&
                dv_q8_0_source_type(t[i]) < 0)
                return 0;
    }
    return 1;
}

/* Every projection and the classifier are F16 (cls_type: F16 unless the
 * output tensor is stored Q8_0, Q6_K or Q4_K). */
static int all_f16(const TransformerWeights *w, int n_layers) {
    if (w->wcls_raw && (w->wcls_raw_type == GGUF_TYPE_Q8_0 || w->wcls_raw_type == GGUF_TYPE_Q6_K ||
                        w->wcls_raw_type == GGUF_TYPE_Q4_K))
        return 0;
    for (int l = 0; l < n_layers; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                           w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        for (int i = 0; i < 7; i++)
            if (t[i] != WEIGHT_TYPE_F16) return 0;
    }
    return 1;
}

/* Part 13b (review w8-place-2 F1): batch invariance of a tensor-parallel
 * group as far as cu_tp_same_kernel_rows promises it, what speculative
 * drafts rely on. S slots (S = cu_tp_same_kernel_rows(g, 1), at most 8)
 * each run P tokens of their own in S-row steps, then each slot alone in
 * 1-row steps: the same bits. Under NCCL above 2 ranks S is 1: the ring
 * adds an element in an order that follows the step's element count.
 * Slots 0 and 1 of g from position 0 (g: a group of 2 slots of its own). */
static void tp_invariance(CuTp *g, const int *seq, int V, int n) {
    enum { S_MAX = 2, P = 6 };
    int S = cu_tp_same_kernel_rows(g, 1);
    if (S > S_MAX) S = S_MAX;
    printf("  tensor parallel x%d: same kernels from 1 row up to %d rows (%s)\n", n,
           cu_tp_same_kernel_rows(g, 1), cu_tp_nccl(g) ? "NCCL" : "mapped host memory");
    if (cu_tp_nccl(g) && n > 2)
        TEST_ASSERT(cu_tp_same_kernel_rows(g, 1) == 1,
                    "tensor parallel: NCCL above 2 ranks grows no step");
    float *all = (float *)malloc((size_t)S_MAX * P * V * sizeof(float));
    float *one = (float *)malloc((size_t)V * sizeof(float));
    int ok = all && one;
    int tk[S_MAX], ps[S_MAX], sl[S_MAX];
    unsigned char wt[S_MAX];
    for (int p = 0; ok && p < P; p++) {
        for (int s = 0; s < S; s++) {
            tk[s] = seq[(3 * s + p) % 24];
            ps[s] = p;
            sl[s] = s;
            wt[s] = 1;
        }
        DvStep st = { S, tk, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
        ok &= cu_tp_forward(g, &st, all + (size_t)p * S * V) == 0;
    }
    int exact = 0;
    for (int s = 0; ok && s < S; s++)
        for (int p = 0; p < P; p++) {
            int t = seq[(3 * s + p) % 24], pos = p, slot = s;
            unsigned char w1 = 1;
            DvStep st = { 1, &t, NULL, &pos, &slot, &w1, NULL, NULL, NULL, NULL };
            ok &= cu_tp_forward(g, &st, one) == 0;
            const float *ref = all + ((size_t)p * S + s) * V;
            exact += ok && memcmp(one, ref, (size_t)V * sizeof(float)) == 0;
        }
    printf("  tensor parallel x%d: %d-row vs 1-row steps, %d/%d bit-identical\n", n, S, exact,
           S * P);
    TEST_ASSERT(ok && exact == S * P,
                "tensor parallel: steps up to same_kernel_rows rows give each row its 1-row bits");
    free(all);
    free(one);
}

/* DAVROS_CU_TP4: tensor_parallel through NCCL over devices 0..3. */
static void tensor_parallel(int i0, int i1, LoadedModel *M, CuModel *gm, const int *seq, int n,
                            int nccl);
static void tp4_nccl(LoadedModel *M, CuModel *gm, const int *seq) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 4) {
        printf("  (DAVROS_CU_TP4: %d devices) tensor parallel x4 through NCCL skipped\n", n);
        return;
    }
    tensor_parallel(-1, -1, M, gm, seq, 4, 1);
}

/* Part 9: batch invariance as far as the module promises it
 * (cu_model_same_kernel_rows, what speculative drafts rely on): S slots,
 * each P tokens of its own, in S-row steps, then each slot alone in 1-row
 * steps: the same bits. S is the row count a 1-row step may grow to, at
 * most 16 (Q8_0: 16; F16: 8; weights that take cuBLAS from 8 rows: 7). */
/* Row 3-13: a part made with its KV in blocks the host names (kv_blocks, the tables out of
 * id order and slot 1's blocks between slot 0's) against the fixed table: the same steps (a
 * 40-row prompt of slot 0 crossing three blocks beside slot 1's first row, which the device
 * puts before the prompt rows, then two-row decode steps) give the same logits, bit for
 * bit; cu_model_kv_blocks reports each; a paged part has no kv_io. */
static void paged_kv(CuDev *d, const LoadedModel *M) {
    static const int T0[8] = { 9, 2, 14, 5, 11, 0, 7, 3 }, T1[8] = { 4, 12, 1, 15, 6, 10, 13, 8 };
    const int *const tbl1[2] = { T0, T1 };
    const int V = M->config.vocab_size;
    char err[256] = "";
    CuModel *g[2] = { NULL, NULL };
    for (int k = 0; k < 2; k++)
        g[k] = cu_model_create_paged(d, &M->config, &M->weights, &M->moe_config, 0,
                                     M->config.n_layers, 2, 128, 48, k ? 16 : 0, NULL, err,
                                     sizeof(err));
    float *out[2] = { (float *)malloc((size_t)2 * V * sizeof(float)),
                      (float *)malloc((size_t)2 * V * sizeof(float)) };
    if (!g[0] || !g[1] || !out[0] || !out[1]) {
        printf("  (paged KV: %s) skipped\n", err);
    } else {
        int q8;
        size_t bpp;
        TEST_ASSERT(cu_model_kv_blocks(g[0]) == 0 && cu_model_kv_blocks(g[1]) == 16,
                    "paged KV: the part reports its blocks");
        TEST_ASSERT(cu_model_kv_info(g[1], &q8, &bpp) != 0, "paged KV: a paged part has no kv_io");
        int same = 1;
        /* A read of a position no step wrote must show. A NaN pool would not: on CUDA a NaN
         * in the KV does not reach the logits (an A10G: after a row read three NaN positions,
         * none of its logits was). So the two models' pools begin as different bytes, and
         * such a read gives the two models different logits, which the compare below sees.
         * The first row proves it: position 3 of a sequence no step wrote reads positions 0
         * to 2 as they are. (Slot 1's rows below write those again before a row reads them.) */
        int ok = cu_model_test_kv_fill(g[0], 0x00) == 0 && cu_model_test_kv_fill(g[1], 0x3c) == 0;
        {
            int tk3 = 5, ps3 = 3, sl3 = 1;
            unsigned char w3 = 1;
            const int *tb3[1] = { T1 };
            DvStep st3 = { 1, &tk3, NULL, &ps3, &sl3, &w3, NULL, NULL, NULL, NULL };
            cu_model_set_tables(g[1], tb3);
            TEST_ASSERT(ok && cu_model_forward(g[0], &st3, out[0]) == 0 &&
                            cu_model_forward(g[1], &st3, out[1]) == 0 &&
                            memcmp(out[0], out[1], (size_t)V * sizeof(float)) != 0,
                        "paged KV: a row that reads positions no step wrote differs between "
                        "the two pools");
        }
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
                DvStep st = { n, tk, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
                cu_model_set_tables(g[k], k ? tb : NULL);
                ok = cu_model_forward(g[k], &st, out[k]) == 0;
            }
            if (ok) same &= memcmp(out[0], out[1], (size_t)2 * V * sizeof(float)) == 0;
        }
        TEST_ASSERT(ok, "paged KV: both parts ran");
        printf("  paged KV: %s\n", same ? "same bits" : "differ");
        TEST_ASSERT(same, "paged KV: logits bit-identical to the fixed table");
        /* A recurrent model's row also reads its slot's own state, so another slot's row on
         * the same table is not the same row there: the checks below need a model whose
         * state is its KV. */
        if (moe_is_recurrent(&M->moe_config)) {
            printf("  (a recurrent state is the slot's, not the table's) shared-table checks "
                   "skipped\n");
            free(out[0]);
            free(out[1]);
            cu_model_free(g[0]);
            cu_model_free(g[1]);
            return;
        }
        /* The blocks are the table's, not the slot's: slot 1's row with slot 0's table (a
         * shared prefix) gives slot 0's next logits. */
        int tk = 999, ps = 48, s0 = 0, s1 = 1;
        unsigned char w1 = 1;
        const int *tb0[1] = { T0 };
        DvStep a = { 1, &tk, NULL, &ps, &s0, &w1, NULL, NULL, NULL, NULL };
        DvStep b = { 1, &tk, NULL, &ps, &s1, &w1, NULL, NULL, NULL, NULL };
        cu_model_set_tables(g[1], tb0);
        ok = ok && cu_model_forward(g[0], &a, out[0]) == 0 &&
             cu_model_forward(g[1], &b, out[1]) == 0;
        TEST_ASSERT(ok && memcmp(out[0], out[1], (size_t)V * sizeof(float)) == 0,
                    "paged KV: a row reads its table's blocks, whatever its slot");
        /* Copy-on-write (cu_model_kv_block_copy): positions 32-35 of slot 0's block T0[2]
         * copied into block T1[1] (never written), then a row at position 36 on the table
         * { T0[0], T0[1], T1[1] } reads them from the copy: the logits of slot 0's own row at
         * 36, bit for bit. */
        const int cw[3] = { T0[0], T0[1], T1[1] };
        const int *tbc[1] = { cw };
        int tk36 = 136, ps36 = 36;
        DvStep c0 = { 1, &tk36, NULL, &ps36, &s0, &w1, NULL, NULL, NULL, NULL };
        DvStep c1 = { 1, &tk36, NULL, &ps36, &s1, &w1, NULL, NULL, NULL, NULL };
        TEST_ASSERT(cu_model_kv_block_copy(g[1], T0[2], T0[2], 4) != 0 &&
                        cu_model_kv_block_copy(g[1], T0[2], T1[1], 17) != 0 &&
                        cu_model_kv_block_copy(g[0], T0[2], T1[1], 4) != 0,
                    "paged KV: a copy onto itself, of a block's worth plus one, or unpaged fails");
        ok = ok && cu_model_kv_block_copy(g[1], T0[2], T1[1], 4) == 0;
        cu_model_set_tables(g[1], tbc);
        ok = ok && cu_model_forward(g[0], &c0, out[0]) == 0 &&
             cu_model_forward(g[1], &c1, out[1]) == 0;
        TEST_ASSERT(ok && memcmp(out[0], out[1], (size_t)V * sizeof(float)) == 0,
                    "paged KV: a block's first rows copied, a row after them reads the copy");
    }
    free(out[0]);
    free(out[1]);
    cu_model_free(g[0]);
    cu_model_free(g[1]);
}

static void batch_invariance(CuDev *d, const LoadedModel *M) {
    enum { S_MAX = 16, P = 12 };
    char err[256] = "";
    int V = M->config.vocab_size;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, M->config.n_layers, S_MAX, P,
                                 S_MAX, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (16 slots)");
    float *all = (float *)malloc((size_t)S_MAX * P * V * sizeof(float)), *one = (float *)malloc((size_t)V * sizeof(float));
    if (!g || !all || !one) { printf("  %s\n", err); free(all); free(one); cu_model_free(g); return; }
    int S = cu_model_same_kernel_rows(g, 1);
    printf("  same kernels from 1 row up to %d rows\n", S);
    TEST_ASSERT(S >= 1 && S <= S_MAX, "same_kernel_rows within the part's rows");
    if (all_q8(&M->weights, M->config.n_layers)) TEST_ASSERT(S == S_MAX, "Q8_0: the same kernels up to 16 rows");
    if (all_f16(&M->weights, M->config.n_layers))
        TEST_ASSERT(S == CU_GEMV_F16_ROWS, "F16: the same kernels up to CU_GEMV_F16_ROWS rows");
    int tk[S_MAX], ps[S_MAX], sl[S_MAX];
    unsigned char wt[S_MAX];
    for (int p = 0; p < P; p++) {
        for (int s = 0; s < S; s++) { tk[s] = 1 + (37 * s + 11 * p) % 1000; ps[s] = p; sl[s] = s; wt[s] = 1; }
        TEST_ASSERT(fwd(g, tk, ps, sl, wt, S, all + (size_t)p * S * V) == 0, "gpu S-row step");
    }
    int exact = 0;
    double worst = 0;
    for (int s = 0; s < S; s++)
        for (int p = 0; p < P; p++) {
            int t = 1 + (37 * s + 11 * p) % 1000;
            unsigned char w1 = 1;
            TEST_ASSERT(fwd(g, &t, &p, &s, &w1, 1, one) == 0, "gpu 1-row step");
            const float *ref = all + ((size_t)p * S + s) * V;
            double e = max_diff(one, ref, V);
            if (e > worst) worst = e;
            exact += memcmp(one, ref, (size_t)V * sizeof(float)) == 0;
        }
    printf("  batch invariance: %d-row vs 1-row steps, max |logit diff| %.2e of the range, %d/%d bit-identical\n",
           S, worst, exact, S * P);
    TEST_ASSERT(exact == S * P, "batch invariance: S-row and 1-row steps give the same bits");
    /* The Q8_0 GEMV's two kernels (dp4a, int8 tensor cores) at one row. */
    int prev = cu_gemv_q8_mma_rows(1);
    if (cu_gemv_q8_mma_usable()) {
        int same = 0;
        for (int p = 0; p < P; p++) {
            int t = 1 + 11 * p, s = 0;
            unsigned char w1 = 1;
            TEST_ASSERT(fwd(g, &t, &p, &s, &w1, 1, one) == 0, "gpu 1-row step on tensor cores");
            same += memcmp(one, all + (size_t)p * S * V, (size_t)V * sizeof(float)) == 0;
        }
        printf("  Q8_0 GEMV on tensor cores at 1 row: %d/%d bit-identical to dp4a\n", same, P);
        TEST_ASSERT(same == P, "Q8_0 GEMV: tensor cores and dp4a give the same bits");
    } else {
        printf("  (no int8 tensor-core GEMV on this device) skipped\n");
    }
    cu_gemv_q8_mma_rows(prev > 0 ? prev : 0);
    free(all); free(one);
    cu_model_free(g);
}

/* Every projection runs integer dots on 8-bit activations: Q8_0 (stored
 * so, or converted at upload), Q4_K or Q6_K. */
static int q8_dot_projections(const TransformerWeights *w, int n_layers) {
    for (int l = 0; l < n_layers; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                           w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        for (int i = 0; i < 7; i++)
            if (t[i] != WEIGHT_TYPE_Q8_0 && t[i] != WEIGHT_TYPE_Q8_0_R16 &&
                t[i] != WEIGHT_TYPE_Q4K && t[i] != WEIGHT_TYPE_Q4K_X8 &&
                t[i] != WEIGHT_TYPE_Q6K && dv_q8_0_source_type(t[i]) < 0)
                return 0;
    }
    return 1;
}

/* Row 5-274: a part with its sliding-window layers' KV in blocks of their own
 * (cu_model_create_swa) against the one-kind paged part, over the test model with a window
 * of SW_WIN on every other layer. Two sequences run SW_POS positions each, as prompt chunks
 * of 16 and 12 rows beside the other's rows (so the chunks start at many offsets from the
 * window), then one-row steps. The sliding tables follow the host's rule (batch_core's
 * swa_trim): after a step a sequence gives back its sliding blocks wholly below its next
 * row + 1 - window - DV_SWA_MARGIN, and a block given back is the next one either sequence
 * takes. Their entries are then SW_POISON, an id far past the cache, so a kernel that read
 * one would fault. The logits are bit-identical in every step; the part reports its
 * blocks and the sliding layers' share of a position, and holds less device memory than
 * the one-kind part, by the sliding blocks it does not hold. */
#define SW_WIN 24
#define SW_POS 224
#define SW_FULL 256           /* full blocks of either part: more than the run takes */
#define SW_SLIDE 20           /* sliding blocks: more than two windows and a step need */
#define SW_POISON (1 << 28)
static void paged_swa(CuDev *d, LoadedModel *M) {
    const int V = M->config.vocab_size, win = M->config.swa_window, pat = M->config.swa_pattern;
    const int L = M->config.n_layers;
    if (M->moe_config.has_linear_attn || M->moe_config.has_mla) {
        printf("  (Qwen3.5's and MLA's parts keep one kind of block) sliding blocks skipped\n");
        return;
    }
    M->config.swa_window = SW_WIN;
    /* Gemma 4's pattern sets each layer's head width and KV heads: it keeps its own. */
    if (M->moe_config.attn_head_dim_swa <= 0 && M->config.kv_heads_global <= 0)
        M->config.swa_pattern = 2;
    const int kb[2] = { SW_FULL, SW_SLIDE };
    char err[256] = "";
    /* Both parts without F16 copies, as part 12's: a part takes copies out of the memory
     * free when it is made, so the second holds fewer than the first where the device has
     * no room for two sets (a K-quant 1.7B model on a 16 GiB card), and the difference
     * below would be the copies', not the blocks'. */
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    CuModel *one = cu_model_create_paged(d, &M->config, &M->weights, &M->moe_config, 0, L, 2,
                                         SW_POS, 32, SW_FULL, NULL, err, sizeof(err));
    CuModel *two = one ? cu_model_create_swa(d, &M->config, &M->weights, &M->moe_config, 0, L, 2,
                                             SW_POS, 32, kb, err, sizeof(err))
                       : NULL;
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    float *out[2] = { (float *)malloc((size_t)32 * V * sizeof(float)),
                      (float *)malloc((size_t)32 * V * sizeof(float)) };
    if (!one || !two || !out[0] || !out[1]) {
        printf("  (sliding blocks: %s) skipped\n", err);
    } else {
        const size_t bpp = cu_model_kv_bytes_per_pos(&M->config, &M->moe_config, 0, L);
        const size_t bps = cu_model_kv_bytes_per_pos_swa(&M->config, &M->moe_config, 0, L);
        const size_t extra = cu_model_swa_fixed_bytes(&M->config, &M->moe_config, 0, L, 2,
                                                      SW_POS, 32);
        const long long want = (long long)(SW_FULL - SW_SLIDE) * 16 * (long long)bps;
        const long long drop = (long long)cu_model_device_bytes(one) -
                               (long long)cu_model_device_bytes(two);
        TEST_ASSERT(cu_model_kv_blocks_swa(one) == 0 && cu_model_kv_blocks_swa(two) == SW_SLIDE &&
                        cu_model_kv_blocks(two) == SW_FULL,
                    "sliding blocks: the part reports both kinds");
        TEST_ASSERT(bps > 0 && bps < bpp,
                    "sliding blocks: the sliding layers' share of a position");
        /* Each buffer rounds to whole granules, which extra counts once more. */
        printf("  sliding blocks: %lld bytes less held (%lld for the blocks not held, within "
               "%zu)\n", drop, want, extra);
        TEST_ASSERT(drop >= want - (long long)extra && drop <= want + (long long)extra,
                    "sliding blocks: the part holds less by the sliding blocks it does not hold");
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
                DvStep st = { n, tk, NULL, ps, sl, wt, NULL, NULL, tf, k ? ts : NULL };
                cu_model_set_tables(k ? two : one, tf);
                if (k) cu_model_set_tables_swa(two, ts);
                ok = cu_model_forward(k ? two : one, &st, out[k]) == 0;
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
        printf("  sliding blocks: %d steps, %d sliding blocks given back, %d taken from %d, %s\n",
               steps, given, held[0] + held[1], SW_SLIDE, same ? "same bits" : "differ");
        TEST_ASSERT(ok, "sliding blocks: both parts ran every step");
        TEST_ASSERT(given > 0 && held[0] + held[1] > SW_SLIDE,
                    "sliding blocks: blocks given back were taken again");
        TEST_ASSERT(same, "sliding blocks: logits bit-identical to the one-kind part");
        TEST_ASSERT(cu_model_kv_block_copy(two, 0, 1, 4) != 0,
                    "sliding blocks: a part with two kinds takes no block copy");
    }
    free(out[0]);
    free(out[1]);
    cu_model_free(two);
    cu_model_free(one);
    M->config.swa_window = win;
    M->config.swa_pattern = pat;
}

/* Part 9c (row 5-187): Q4_K and Q6_K projections on 8-bit activations run
 * the integer GEMV through CU_GEMV_MAX_ROWS rows, as Q8_0 does, so the
 * layers without the classifier (part 17's first part; the tests' head is
 * an F16 table on cuBLAS from 8 rows) keep a 1-row step's kernels up to 16
 * rows: S-row steps give every hidden row the bits of 1-row steps. Skipped
 * unless every projection is Q8_0, Q4_K or Q6_K on the device. */
static void kq8_invariance(CuDev *d, const LoadedModel *M) {
    enum { S_MAX = CU_GEMV_MAX_ROWS, P = 4 };
    const int L = M->config.n_layers, dim = M->config.dim;
    if (!q8_dot_projections(&M->weights, L - 1)) {
        printf("  (projections not all on 8-bit integer GEMVs) part 9c skipped\n");
        return;
    }
    char err[256] = "";
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, L - 1, S_MAX, P,
                                 S_MAX, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the layers but the last (16 slots)");
    float *all = (float *)malloc((size_t)S_MAX * P * dim * sizeof(float));
    float *one = (float *)malloc((size_t)dim * sizeof(float));
    if (!g || !all || !one) {
        printf("  %s\n", err);
        free(all); free(one); cu_model_free(g);
        return;
    }
    const int S = cu_model_same_kernel_rows(g, 1);
    printf("  8-bit integer GEMVs: the same kernels from 1 row up to %d rows\n", S);
    TEST_ASSERT(S == S_MAX, "8-bit integer GEMVs: 1-row steps may grow to 16 rows");
    int tk[S_MAX], ps[S_MAX], sl[S_MAX];
    unsigned char wt[S_MAX];
    for (int p = 0; p < P; p++) {
        for (int s = 0; s < S_MAX; s++) {
            tk[s] = 1 + (37 * s + 11 * p) % 1000; ps[s] = p; sl[s] = s; wt[s] = 1;
        }
        TEST_ASSERT(fwd(g, tk, ps, sl, wt, S_MAX, all + (size_t)p * S_MAX * dim) == 0,
                    "gpu 16-row step");
    }
    int exact = 0;
    for (int s = 0; s < S_MAX; s++)
        for (int p = 0; p < P; p++) {
            int t = 1 + (37 * s + 11 * p) % 1000;
            unsigned char w1 = 1;
            TEST_ASSERT(fwd(g, &t, &p, &s, &w1, 1, one) == 0, "gpu 1-row step");
            exact += memcmp(one, all + ((size_t)p * S_MAX + s) * dim,
                            (size_t)dim * sizeof(float)) == 0;
        }
    printf("  8-bit integer GEMVs: 16-row vs 1-row steps, %d/%d hidden rows bit-identical\n",
           exact, S_MAX * P);
    TEST_ASSERT(exact == S_MAX * P, "8-bit integer GEMVs: 16-row and 1-row steps, the same bits");
    free(all); free(one);
    cu_model_free(g);
}

/* The trial that picks each weight shape's cuBLASLt algorithm (row 5-355): the first offers, read
 * one bit wrong in one output row, must lose their place, whichever of the trial's rows it is. An
 * RTX PRO 6000 has algorithms that fail the trial on their own (mixed_invariance's chunks); this
 * shows on any card that a failed trial counts. */
static void gemm_trial(CuModel *g) {
    enum { SHAPES = 32, R = 64, OFFERS = 8 };
    static const int row[] = { 1, R - 1, R, R + 2, 2 * R + 1 };
    int own[SHAPES], got[SHAPES], picked = 0, moved = 0, asked = 0;
    const int n = cu_model_test_lt_offers(g, 0, 0, own, SHAPES);
    TEST_ASSERT(n <= SHAPES && (n > 0 || !CU_TENSOR_CORES), "the shapes that take cuBLASLt");
    printf("  cuBLASLt algorithm per shape, of the offers:");
    for (int k = 0; k < n; k++) {
        printf(" %d", own[k]);
        picked += own[k] >= 0;
    }
    for (size_t i = 0; i < sizeof(row) / sizeof(*row); i++)
        for (int bad = 1; bad <= OFFERS; bad++) {
            cu_model_test_lt_offers(g, bad, row[i], got, SHAPES);
            for (int k = 0; k < n; k++, asked++)
                moved += own[k] >= bad ? got[k] == own[k] : got[k] == -1 || got[k] >= bad;
        }
    printf("; a failed trial moves the pick %d/%d\n", moved, asked);
    TEST_ASSERT(picked == n, "every shape has an algorithm that passes the trial");
    TEST_ASSERT(moved == asked, "an algorithm whose rows differ in the trial is not taken");
}

/* A prompt of P rows into slot 0 of g, its first step `first` rows and the rest one step, then the
 * next row alone: the last row's logits into lg, the next row's into lg + V. Returns 0, or -1. */
static int prompt_two_steps(CuModel *g, int P, int first, float *lg, int V) {
    int *tk = (int *)malloc(3 * (size_t)P * sizeof(int)), *ps = tk + P, *sl = tk + 2 * P;
    unsigned char *wt = (unsigned char *)calloc((size_t)P, 1);
    int ok = tk && wt;
    for (int i = 0; ok && i < P; i++) { tk[i] = 1 + (37 * i) % 1000; ps[i] = i; sl[i] = 0; }
    if (ok) wt[P - 1] = 1;
    if (ok && first < P)
        ok = fwd(g, tk, ps, sl, wt, first, lg) == 0 &&
             fwd(g, tk + first, ps + first, sl, wt + first, P - first, lg) == 0;
    else if (ok)
        ok = fwd(g, tk, ps, sl, wt, P, lg) == 0;
    const int t = 7, slot = 0;
    ok = ok && fwd(g, &t, &P, &slot, wt + P - 1, 1, lg + V) == 0;
    free(tk); free(wt);
    return ok ? 0 : -1;
}

/* A step of more rows than one cuBLASLt call takes runs as several calls (row 5-356): the bits of
 * a prompt of P rows in two steps of P / 2, whatever a call's rows. First at the shapes' own
 * calls, where a card has one shorter than P: a step of one call and one row, and of P. Then at
 * calls of 20 rows, which every card can run: 21 rows (a last call of one row) and P. */
static void gemm_calls(CuModel *g, int P, int V) {
    enum { SMALL = 20 };
    const int own = cu_model_test_lt_call(g, 0);
    TEST_ASSERT(own >= P / 2 || !CU_TENSOR_CORES, "a cuBLASLt call takes 512 rows");
    if (own == 0) {
        printf("  (no cuBLASLt here) GEMM calls skipped\n");
        return;
    }
    cu_model_set_graphs(g, 0);   /* a graph would replay the calls it was recorded with */
    float *ref = (float *)malloc((size_t)4 * V * sizeof(float)), *lg = ref + (size_t)2 * V;
    int ok = ref && prompt_two_steps(g, P, P / 2, ref, V) == 0;
    TEST_ASSERT(ok, "a prompt in two steps");
    const struct { int call, first; } c[] = {
        { 0, own < P ? own + 1 : P }, { 0, P }, { SMALL, SMALL + 1 }, { SMALL, P } };
    for (size_t i = 0; ok && i < sizeof(c) / sizeof(*c); i++) {
        cu_model_test_lt_call(g, c[i].call);
        const int same = prompt_two_steps(g, P, c[i].first, lg, V) == 0 &&
                         memcmp(lg, ref, (size_t)2 * V * sizeof(float)) == 0;
        printf("  a prompt's first step of %d rows in calls of %d: %s\n", c[i].first,
               c[i].call ? c[i].call : own, same ? "bit-identical" : "DIFFERS");
        TEST_ASSERT(same, "a step's bits do not depend on the rows of its GEMM calls");
    }
    free(ref);
}

/* A part's max_rows is a setting (--parallel-batch), so it must not choose a kernel (row 5-356):
 * parts made with 8 to 1024 rows take the same cuBLASLt algorithm for every weight shape. */
static void gemm_max_rows(CuDev *d, const LoadedModel *M) {
    enum { SHAPES = 32, P = 1024 };
    static const int rows[] = { 8, 48, 256, 512, P };
    enum { PARTS = sizeof(rows) / sizeof(*rows) };
    if (M->config.seq_len <= P) {
        printf("  (the model's context is shorter than %d) max_rows and picks skipped\n", P);
        return;
    }
    char err[256] = "";
    int pick[PARTS][SHAPES], n[PARTS] = { 0 }, made = 0, same = 0, asked = 0;
    CuModel *g = NULL;
    for (int i = 0; i < PARTS; i++) {
        cu_model_free(g);
        g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, M->config.n_layers, 1,
                            P + 1, rows[i], err, sizeof(err));
        if (!g) { printf("  max_rows %d: %s\n", rows[i], err); continue; }
        made++;
        n[i] = cu_model_test_lt_offers(g, 0, 0, pick[i], SHAPES);
        printf("  max_rows %4d: cuBLASLt algorithm per shape:", rows[i]);
        for (int k = 0; k < n[i] && k < SHAPES; k++) printf(" %d", pick[i][k]);
        printf("\n");
    }
    TEST_ASSERT(made == PARTS, "parts of 8, 48, 256, 512 and 1024 rows");
    for (int i = 0; i < PARTS; i++)
        for (int k = 0; k < n[0] && k < SHAPES; k++, asked++)
            same += n[i] == n[0] && pick[i][k] == pick[0][k];
    TEST_ASSERT(same == asked, "max_rows does not choose a weight shape's algorithm");
    if (g) gemm_calls(g, P, M->config.vocab_size);
    cu_model_free(g);
}

/* Part 9b (row 5-147, ROADMAP 3.18): a request's logits whatever else
 * is in its steps. Slot 0 decodes D tokens alone, in 1-row steps; slot 1
 * the same tokens with another slot's prompt chunk in each step, 1 to 64 rows
 * (each size takes other kernels on master: the GEMV, cu_kq_gemm,
 * cuBLAS at other row counts), with or without more decode rows: the
 * same bits at every step. And a prompt of P rows in one step against the
 * same tokens in another slot, cut into chunks that share their steps
 * with decode rows: the same KV (the next row's logits) and the same
 * first logits. */
static void mixed_invariance(CuDev *d, const LoadedModel *M) {
    enum { D = 6, P = 40 };
    static const int chunk[D] = { 1, 7, 9, 17, 33, 64 };
    char err[256] = "";
    const int V = M->config.vocab_size;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                 M->config.n_layers, 8, 256, MIX_ROWS, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (8 slots, 96 rows)");
    float *ref = (float *)malloc((size_t)D * V * sizeof(float));
    float *out = (float *)malloc((size_t)8 * V * sizeof(float));
    MixStep *s = (MixStep *)malloc(sizeof(MixStep));
    if (!g || !ref || !out || !s) {
        printf("  %s\n", err);
        free(ref); free(out); free(s);
        cu_model_free(g);
        return;
    }
    gemm_trial(g);
    /* Slot 0 alone: positions 0 .. D - 1, one row a step. */
    for (int p = 0; p < D; p++) {
        s->n = 0;
        mix_add(s, 0, p, 1, 1);
        TEST_ASSERT(fwd(g, s->tk, s->ps, s->sl, s->wt, s->n, ref + (size_t)p * V) == 0,
                    "slot 0 alone");
    }
    /* Slot 1, slot 0's tokens in mixed steps: its row first or last,
     * with a prompt chunk of slot 2 or 3 and, every other step, a decode
     * row of slot 4. Then again with graphs off: every step launches
     * eagerly and embeds its rows in pieces under their copy (record_in),
     * decode rows before the chunk's on the device whatever the step's
     * order. The second pass writes slots 1 and 4 at the same positions
     * with the same tokens. */
    int exact = 0, at2 = 0, at3 = 0;
    for (int pass = 0; pass < 2; pass++) {
        cu_model_set_graphs(g, pass == 0);
        for (int p = 0; p < D; p++) {
            s->n = 0;
            const int pc = p % 2 ? 3 : 2, k = chunk[p];
            int *at = pc == 2 ? &at2 : &at3;
            if (p % 3 == 1) mix_add(s, pc, *at, k, 0);
            if (p % 2) mix_add(s, 4, p / 2, 1, 1);
            int me = mix_add(s, 1, p, 1, 1);
            if (p % 3 != 1) mix_add(s, pc, *at, k, 0);
            *at += k;
            TEST_ASSERT(fwd(g, s->tk, s->ps, s->sl, s->wt, s->n, out) == 0, "mixed step");
            exact += memcmp(out + (size_t)me * V, ref + (size_t)p * V,
                            (size_t)V * sizeof(float)) == 0;
        }
    }
    cu_model_set_graphs(g, 1);
    printf("  mixed steps: a decode row with prompt chunks of 1-64 rows, graphs on and off, "
           "%d/%d bit-identical\n", exact, 2 * D);
    TEST_ASSERT(exact == 2 * D, "a decode row's logits do not depend on the step's other rows");
    /* Steps past the graphs' row limit embed their rows in pieces under
     * the copy (record_in): slot 0's row at position D alone, then slot
     * 1's (the same token and position) behind decode rows of slots 4 and
     * 5 with a chunk of slot 2 after it, 90 rows in all, so the row is in
     * neither the first piece's first row nor its own step order. */
    s->n = 0;
    mix_add(s, 0, D, 1, 1);
    TEST_ASSERT(fwd(g, s->tk, s->ps, s->sl, s->wt, s->n, ref) == 0, "slot 0 alone");
    s->n = 0;
    mix_add(s, 4, 3, 1, 1);   /* slot 4's next position: it holds 0-2 */
    mix_add(s, 5, 0, 1, 1);
    int me = mix_add(s, 1, D, 1, 1);
    mix_add(s, 2, at2, 87, 0);   /* slot 2 holds positions 0 .. at2 - 1 (of 256) */
    TEST_ASSERT(s->n == 90 && fwd(g, s->tk, s->ps, s->sl, s->wt, s->n, out) == 0,
                "a 90-row mixed step");
    const int big = memcmp(out + (size_t)me * V, ref, (size_t)V * sizeof(float)) == 0;
    printf("  a decode row in a 90-row mixed step (no graph, rows embedded in pieces): %s\n",
           big ? "bit-identical" : "DIFFERS");
    TEST_ASSERT(big, "a decode row's logits in a step past the graphs' row limit");
    /* A prompt of P rows in one step (slot 6, of mix_add's tokens for
     * slots 6 and 7) against the same tokens cut into chunks (slot 7): 5,
     * 16 and 19 rows, slot 5's decode row in front of each; 38 and 2 rows
     * alone (the engine's cut where the last chunk would have been one
     * row: batch_core.c plan); 38 and 2 rows behind decode rows of slots 4
     * and 5. After each, the next row alone in both slots. Each cut
     * writes positions 0 .. P - 1 of slot 7 again, all that its rows read. */
    static const int cuts[3][4] = { { 5, 16, 19, 0 }, { 38, 2, 0, 0 }, { 38, 2, 0, 0 } };
    s->n = 0;
    me = mix_add(s, 6, 0, P, 1);
    TEST_ASSERT(fwd(g, s->tk, s->ps, s->sl, s->wt, s->n, out) == 0, "prompt in one step");
    memcpy(ref, out + (size_t)me * V, (size_t)V * sizeof(float));
    s->n = 0;
    mix_add(s, 6, P, 1, 1);
    TEST_ASSERT(fwd(g, s->tk, s->ps, s->sl, s->wt, s->n, ref + V) == 0,
                "next row of the one-step prompt");
    int same = 0;
    for (int k = 0, dp = 0; k < 3; k++) {
        for (int c = 0, p0 = 0; cuts[k][c]; p0 += cuts[k][c], c++) {
            const int last = !cuts[k][c + 1];
            s->n = 0;
            if (k != 1) mix_add(s, 5, dp++, 1, 1);
            if (k == 2) mix_add(s, 4, 4 + c, 1, 1);   /* slot 4 holds positions 0-3 */
            me = mix_add(s, 7, p0, cuts[k][c], last);
            TEST_ASSERT(fwd(g, s->tk, s->ps, s->sl, s->wt, s->n, out) == 0, "prompt chunk");
        }
        int ok = memcmp(out + (size_t)me * V, ref, (size_t)V * sizeof(float)) == 0;
        s->n = 0;
        mix_add(s, 7, P, 1, 1);
        TEST_ASSERT(fwd(g, s->tk, s->ps, s->sl, s->wt, s->n, out) == 0, "next row");
        ok &= memcmp(out, ref + V, (size_t)V * sizeof(float)) == 0;
        printf("  a %d-row prompt in one step and in chunks (cut %d): %s\n", P, k,
               ok ? "bit-identical" : "DIFFERS");
        same += ok;
    }
    TEST_ASSERT(same == 3, "a prompt's KV and first logits do not depend on its chunks");
    free(ref); free(out); free(s);
    cu_model_free(g);
}

/* Part 9d (row 5-193): greedy rows' ids from the device. Steps of 1, 4
 * and 8 decode rows, first every row wanting logits (want 1), then the same
 * step again on fresh slots with want 2 on some rows (every row, and every
 * other row): cu_model_end_ids gives sample_argmax of the want-1 logits
 * for each want-2 row and -1 for the rest, whose logits come back as
 * before; a step without a want-2 row has no ids (NULL). Mode 2: every row
 * want 2 with an EOS mask (DvStep.mask) of its own unmasked argmax (what an
 * EOG id the model picks under ignore_eos looks like) and the model's EOS
 * id: its id must be the host's argmax with those at -inf, a different
 * token. The tie rule is test_cu_ops' (planted ties against
 * sample_argmax). */
static void greedy_ids(CuDev *d, const LoadedModel *M) {
    enum { S = 8 };
    char err[256] = "";
    const int V = M->config.vocab_size;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, M->config.n_layers,
                                 2 * S, 8, S, err, sizeof(err));
    TEST_ASSERT(g != NULL, "greedy ids: upload the model (16 slots)");
    float *ref = (float *)malloc((size_t)S * V * sizeof(float));
    if (!g || !ref) { printf("  %s\n", err); free(ref); cu_model_free(g); return; }
    static const int sizes[3] = { 1, 4, 8 };
    int ok = 1, checked = 0, moved = 0;
    /* Steps 3-5 repeat 0-2 eagerly (graphs off): there only the want-1
     * rows' logits come back (record_out), and they must be the same. */
    for (int k = 0; k < 6; k++) {
        const int si = k % 3;
        cu_model_set_graphs(g, k < 3);
        for (int mode = 0; mode < 3; mode++) {
            const int n = sizes[si];
            int tk[S], ps[S], sl[S], mid[S][2];
            unsigned char w1[S], w2[S];
            DvMask mk[S];
            for (int r = 0; r < n; r++) {
                tk[r] = 1 + (41 * r + 7 * si) % 1000; ps[r] = 0; sl[r] = r;
                w1[r] = 1;
                w2[r] = mode != 1 || r % 2 == 0 ? 2 : 1;
                mk[r].n = 0;
                mk[r].ids = mid[r];
            }
            DvStep st1 = { n, tk, NULL, ps, sl, w1, NULL, NULL, NULL, NULL };
            ok &= cu_model_forward(g, &st1, ref) == 0;
            ok &= cu_model_end_ids(g) == NULL;
            for (int r = 0; mode == 2 && r < n; r++) {
                mid[r][0] = sample_argmax(ref + (size_t)r * V, V);
                mid[r][1] = M->config.eos_token_id >= 0 && M->config.eos_token_id < V
                                ? M->config.eos_token_id : mid[r][0];
                mk[r].n = 2;
                for (int k = 0; k < 2; k++) ref[(size_t)r * V + mid[r][k]] = -INFINITY;
            }
            for (int r = 0; r < n; r++) sl[r] = S + r;   /* the same rows, fresh slots */
            int fd = -1;
            DvStep st2 = { n, tk, NULL, ps, sl, w2, mode == 2 ? mk : NULL, NULL, NULL, NULL };
            ok &= cu_model_begin(g, &st2, &fd) == 0;
            if (fd >= 0) close(fd);
            const float *lg = cu_model_end(g);
            const int *ids = cu_model_end_ids(g);
            ok &= lg != NULL && ids != NULL;
            for (int r = 0; ok && r < n; r++, checked++) {
                const int want = sample_argmax(ref + (size_t)r * V, V);
                if (w2[r] == 2) ok &= ids[r] == want;
                else ok &= ids[r] == -1 && memcmp(lg + (size_t)r * V, ref + (size_t)r * V,
                                                  (size_t)V * sizeof(float)) == 0;
                moved += mode == 2 && ids[r] != mid[r][0];
            }
        }
    }
    cu_model_set_graphs(g, 1);
    printf("  greedy ids: %d rows in steps of 1, 4 and 8, graphs on and off, %d masked off their "
           "argmax, %s\n", checked, moved,
           ok ? "each the host's pick (want 2) or its logits" : "MISMATCH");
    TEST_ASSERT(ok && checked == 78 && moved == 26,
                "greedy ids: the device's argmax is the host's");
    free(ref);
    cu_model_free(g);
}

/* Part 17: without F16 copies (DAVROS_CU_F16_COPIES_MB=0), a K-quant
 * model's projections from 8 rows run cu_kq_gemm, whose bits do not depend
 * on the other rows, so cu_model_same_kernel_rows(8) of a part without the
 * classifier (layers [0, L - 1), a Gated DeltaNet model's first 8) reaches
 * CU_KQ_MAX_ROWS; the classifier is
 * the tests' BF16 table here (load_model), an F16 weight on cuBLAS. S slots in
 * S-row steps against the same rows in 8-row steps: the same hidden rows,
 * bit for bit. Skipped where the device lacks the kernel or the model's
 * projections are not K-quants: the check names Q4_K (and its x8 repack), Q5_K and
 * Q6_K, so Q8_0, F16 and the loader's repacked forms of other types (Q8_0_R16 on
 * an AVX-512 VNNI host) skip instead of running a check whose premise fails. */
static void kq_invariance(CuDev *d, const LoadedModel *M) {
    enum { S_MAX = CU_KQ_MAX_ROWS, P = 4, B = 8 };
    const int t0 = M->weights.wq_type[0];
    const int kquant = t0 == WEIGHT_TYPE_Q4K || t0 == WEIGHT_TYPE_Q4K_X8 ||
                       t0 == WEIGHT_TYPE_Q5K || t0 == WEIGHT_TYPE_Q6K;
    if (!cu_kq_gemm_usable() || !kquant) {
        printf("  (no K-quant GEMM here, or layer 0's wq is weight type %d, not a K-quant)"
               " part 17 skipped\n", t0);
        return;
    }
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    char err[256] = "";
    int L = M->config.n_layers, dim = M->config.dim;
    /* No classifier: a first part, which hands its hidden rows on. A Gated
     * DeltaNet model's layers amplify the two paths' accumulation-order
     * difference with depth (Qwen3.5-2B Q4_K_M on an RTX 3070 Ti: 3e-4 apart
     * after 1 layer, 2e-3 after 8, 1.6e-2 after 23, with both at 32/32 argmax
     * against the CPU; SmolLM2-1.7B stays near 5e-3), so its check runs on
     * the first 8 layers, where the kernel's difference is what it measures. */
    const int L1 = M->moe_config.has_linear_attn && L - 1 > 8 ? 8 : L - 1;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, L1, S_MAX, P,
                                 S_MAX, err, sizeof(err));
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    TEST_ASSERT(g != NULL, "upload the layers without F16 copies (32 slots)");
    float *all = (float *)malloc((size_t)S_MAX * P * dim * sizeof(float));
    float *eight = (float *)malloc((size_t)B * dim * sizeof(float));
    if (!g || !all || !eight) {
        printf("  %s\n", err);
        free(all); free(eight); cu_model_free(g);
        return;
    }
    cu_model_set_q8_activations(g, 0);   /* Q8_0 shares of K-quant files: the f32 path, as part 9 */
    int S = cu_model_same_kernel_rows(g, B);
    const int K = cu_dev_kq_rows(d);
    printf("  without F16 copies: the same kernels from %d rows up to %d (cu_kq_gemm to %d)\n",
           B, S, K);
    TEST_ASSERT(S == K, "without F16 copies: 8-row steps may grow to the device's cu_kq_gemm rows");
    if (S > S_MAX) S = S_MAX;
    int tk[S_MAX], ps[S_MAX], sl[S_MAX];
    unsigned char wt[S_MAX];
    for (int p = 0; p < P; p++) {
        for (int s = 0; s < S; s++) {
            tk[s] = 1 + (37 * s + 11 * p) % 1000; ps[s] = p; sl[s] = s; wt[s] = 1;
        }
        TEST_ASSERT(fwd(g, tk, ps, sl, wt, S, all + (size_t)p * S * dim) == 0, "gpu S-row step");
    }
    /* The same tokens again, slots b0 .. b0 + 7 in 8-row steps: each
     * position's KV is rewritten with what the S-row step wrote. */
    int exact = 0;
    for (int b0 = 0; b0 + B <= S; b0 += B)
        for (int p = 0; p < P; p++) {
            for (int i = 0; i < B; i++) {
                int s = b0 + i;
                tk[i] = 1 + (37 * s + 11 * p) % 1000; ps[i] = p; sl[i] = s; wt[i] = 1;
            }
            TEST_ASSERT(fwd(g, tk, ps, sl, wt, B, eight) == 0, "gpu 8-row step");
            for (int i = 0; i < B; i++)
                exact += memcmp(eight + (size_t)i * dim, all + ((size_t)p * S + b0 + i) * dim,
                                (size_t)dim * sizeof(float)) == 0;
        }
    printf("  K-quant GEMM: %d-row vs 8-row steps, %d/%d hidden rows bit-identical\n", S, exact,
           S / B * B * P);
    TEST_ASSERT(exact == S / B * B * P,
                "without F16 copies: S-row and 8-row steps give the same bits");
    /* The values: the same 8-row steps on a part with its copies and
     * cu_kq_gemm off (DAVROS_CU_KQ=0, read at create: cuBLAS), and the same
     * rows one at a time on a part without (the f32 GEMV). cu_kq_gemm must
     * sit within 1.5 times cuBLAS's distance from the GEMV, at least
     * GEMM_MAX_REL and at most 5e-2: both GEMMs take f16 inputs, and a deep
     * model amplifies that (gemma-3-1b Q8_0 on sm_120, 25 layers: the two
     * GEMMs 1.64e-2 apart, each 2.6e-2 to 2.8e-2 from the GEMV; row 1-54). */
    setenv("DAVROS_CU_KQ", "0", 1);
    CuModel *gc = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, L1, S_MAX, P,
                                  S_MAX, err, sizeof(err));
    unsetenv("DAVROS_CU_KQ");
    TEST_ASSERT(gc != NULL, "upload the layers with F16 copies");
    if (gc) {
        cu_model_set_q8_activations(gc, 0);
        /* The f32 reference: the same rows one at a time on a part of their own (the GEMV;
         * no copies, so nothing else is held), with its own history. */
        setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
        CuModel *gv = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, L1, B, P, 1,
                                      err, sizeof(err));
        if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
        else unsetenv("DAVROS_CU_F16_COPIES_MB");
        if (gv) cu_model_set_q8_activations(gv, 0);
        float *one = (float *)malloc((size_t)dim * sizeof(float));
        double worst = 0, ekq = 0, ebl = 0;
        for (int p = 0; p < P; p++) {
            for (int i = 0; i < B; i++) {
                tk[i] = 1 + (37 * i + 11 * p) % 1000; ps[i] = p; sl[i] = i; wt[i] = 1;
            }
            TEST_ASSERT(fwd(gc, tk, ps, sl, wt, B, eight) == 0, "gpu 8-row step with copies");
            for (int i = 0; i < B; i++) {
                const float *kq = all + ((size_t)p * S + i) * dim, *bl = eight + (size_t)i * dim;
                double e = rel_l2(kq, bl, dim);
                if (e > worst) worst = e;
                if (!gv || !one || fwd(gv, &tk[i], &ps[i], &sl[i], &wt[i], 1, one) != 0) continue;
                e = rel_l2(kq, one, dim);
                if (e > ekq) ekq = e;
                e = rel_l2(bl, one, dim);
                if (e > ebl) ebl = e;
            }
        }
        const double bound = fmin(fmax(GEMM_MAX_REL, 1.5 * ebl), 5e-2);
        printf("  K-quant GEMM against cuBLAS on the copies: hidden rows' relative L2 %.2e; "
               "against one-row steps %.2e (cuBLAS's %.2e, bound %.2e)\n", worst, ekq, ebl,
               bound);
        TEST_ASSERT(gv && one && ekq < bound,
                    "without F16 copies: as near the one-row steps as cuBLAS, within its bound");
        free(one);
        cu_model_free(gv);
        cu_model_free(gc);
    }
    free(all); free(eight);
    cu_model_free(g);
}

/* Layers [0, L - 1) of M (no classifier: hidden rows out) with F16 copies
 * capped at cap MiB ("": no cap), for part 19. */
static CuModel *part_with_copies(CuDev *d, const LoadedModel *M, const char *cap, int slots,
                                 char *err, size_t err_cap) {
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    if (*cap) setenv("DAVROS_CU_F16_COPIES_MB", cap, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    const int L = M->config.n_layers;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, L - 1, slots, 4,
                                 slots, err, err_cap);
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    cu_model_set_q8_activations(g, 0);   /* the f32 path, as parts 9 and 17 */
    return g;
}

/* Part 19: a weight's kernel at a row count follows from the device, its
 * type and the rows, never from whether its F16 copy fit (copies make the
 * steps past cu_dev_kq_rows faster, nothing else). The layers of a K-quant
 * model with every copy and with none take the same steps of 8, 16, 24
 * and 32 rows: every hidden row has the same bits. Skipped where the
 * device lacks the kernel, the model's projections are not K-quants or
 * Q8_0, or the copies do not all fit. */
static void copies_invariance(CuDev *d, const LoadedModel *M) {
    enum { S_MAX = 32, NR = 4 };
    static const int rows[NR] = { 8, 16, 24, 32 };
    if (!cu_dev_kq_rows(d) || M->weights.wq_type[0] == WEIGHT_TYPE_F16) {
        printf("  (no K-quant GEMM here, or an F16 model) part 19 skipped\n");
        return;
    }
    char err[256] = "";
    const int dim = M->config.dim;
    CuModel *with = part_with_copies(d, M, "", S_MAX, err, sizeof(err));
    size_t weights = 0, copies = 0, want = 0;
    cu_model_memory(with, &weights, &copies, &want);
    if (!with || copies == 0 || copies < want) {
        printf("  (copies %.2f of %.2f GB: not all fit) part 19 skipped\n", (double)copies / 1e9,
               (double)want / 1e9);
        cu_model_free(with);
        return;
    }
    CuModel *none = part_with_copies(d, M, "0", S_MAX, err, sizeof(err));
    cu_model_memory(none, &weights, &copies, &want);
    TEST_ASSERT(none && copies == 0, "part 19: the same layers without F16 copies");
    float *a = (float *)malloc((size_t)S_MAX * dim * sizeof(float));
    float *b = (float *)malloc((size_t)S_MAX * dim * sizeof(float));
    if (!none || !a || !b) {
        printf("  %s\n", err);
        free(a); free(b); cu_model_free(with); cu_model_free(none);
        return;
    }
    /* Every row is position 0 of its own slot, so a step's attention reads
     * only the KV that step wrote. */
    int tk[S_MAX], ps[S_MAX], sl[S_MAX];
    unsigned char wt[S_MAX];
    for (int k = 0; k < NR; k++) {
        const int n = rows[k];
        for (int s = 0; s < n; s++) {
            tk[s] = 1 + (29 * s + 13 * k) % 1000; ps[s] = 0; sl[s] = s; wt[s] = 1;
        }
        int ok = fwd(with, tk, ps, sl, wt, n, a) == 0 && fwd(none, tk, ps, sl, wt, n, b) == 0;
        int same = 0;
        for (int s = 0; ok && s < n; s++)
            same += memcmp(a + (size_t)s * dim, b + (size_t)s * dim, dim * sizeof(float)) == 0;
        char msg[160];
        snprintf(msg, sizeof(msg),
                 "%d-row step: every F16 copy and none give the same bits (%d/%d rows, max %.2e)",
                 n, same, n, ok ? max_diff(a, b, n * dim) : 1.0);
        printf("  %s\n", msg);
        TEST_ASSERT(ok && same == n, msg);
    }
    free(a); free(b);
    cu_model_free(none);
    cu_model_free(with);
}

/* Runs a P-row prompt into slot s of g in chunks: chunk k holds size(k)
 * rows (at most S, cu_model_same_kernel_rows(g, 1)); every row but the
 * last wants no logits, as the engine sends a prompt. The last row's logits
 * go to out. */
static int prompt_in_chunks(CuModel *g, int s, int P, int S, int by_s, float *out) {
    int tk[16], ps[16], sl[16];
    unsigned char wt[16];
    for (int p = 0, k = 0; p < P; k++) {
        int n = by_s ? S : 1 + k % S;
        if (n > P - p) n = P - p;
        for (int i = 0; i < n; i++) {
            tk[i] = 1 + (53 * (p + i)) % 1000; ps[i] = p + i; sl[i] = s; wt[i] = p + i == P - 1;
        }
        if (fwd(g, tk, ps, sl, wt, n, out) != 0) return -1;
        p += n;
    }
    return 0;
}

/* Part 15: a prompt's chunking (ROADMAP 3.18). The same prompt into slot
 * 0 in chunks of S rows and into slot 1 in chunks of 1, 2, .., S rows (S
 * as in part 9, so every chunk runs the GEMVs a 1-row step runs), then one
 * decode row in each: the prompt's last logits and the decode row's have
 * the same bits, so the prompt's KV does not depend on how a step groups
 * it. A prompt row takes the run attention kernel however few of its
 * prompt's rows share its step; a row that wants logits, the one-row
 * kernel. */
static void prompt_chunks(CuDev *d, const LoadedModel *M) {
    enum { P = 23 };
    char err[256] = "";
    int V = M->config.vocab_size;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                 M->config.n_layers, 2, P + 1, 16, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (prompt chunks)");
    float *lg = (float *)malloc((size_t)4 * V * sizeof(float));
    if (!g || !lg) { printf("  %s\n", err); free(lg); cu_model_free(g); return; }
    int S = cu_model_same_kernel_rows(g, 1);
    if (S > 16) S = 16;
    int ok = 1;
    for (int s = 0; s < 2; s++) {
        unsigned long long b0 = cu_model_run_blocks(g);
        ok &= prompt_in_chunks(g, s, P, S, s == 0, lg + (size_t)s * V) == 0;
        int t = 4649, p = P;
        unsigned char w1 = 1;
        ok &= fwd(g, &t, &p, &s, &w1, 1, lg + (size_t)(2 + s) * V) == 0;
        printf("  prompt of %d rows in chunks of %s: %llu run blocks\n", P, s == 0 ? "S" : "1..S",
               cu_model_run_blocks(g) - b0);
    }
    TEST_ASSERT(ok, "gpu prompt chunks and decode rows");
    int same_last = memcmp(lg, lg + V, (size_t)V * sizeof(float)) == 0;
    int same_next = memcmp(lg + (size_t)2 * V, lg + (size_t)3 * V, (size_t)V * sizeof(float)) == 0;
    printf("  prompt chunks of %d rows against 1..%d: last row %s, next row %s "
           "(max |logit diff| %.2e)\n", S, S,
           same_last ? "bit-identical" : "differs", same_next ? "bit-identical" : "differs",
           max_diff(lg + (size_t)3 * V, lg + (size_t)2 * V, V));
    TEST_ASSERT(same_last && same_next, "prompt chunks: the same bits however the prompt is cut");
    free(lg);
    cu_model_free(g);
}

/* Part 16: the 8-bit KV cache (--kv-type i8 on the GPU, DAVROS_CU_KV=q8
 * here) with f32 activations, as test_vk_model part 13. An 8-bit cache
 * moves logits by more than accumulation order, so the reference is the
 * CPU's own 8-bit cache (one scale per head row, where the GPU has one per
 * 32 elements): both read every position quantized, the newest included,
 * and both are scored against the CPU's F32 cache on the same 40 tokens
 * (the 8 prompt tokens, then the F32 reference's greedy tokens). The GPU
 * must be no further off than the CPU's 8-bit path (mean KL divergence,
 * 2x and 1e-4 of slack) and agree with the F32 argmax as often less 2.
 * Then the prompt as one 8-row step (the prompt-run kernel on the 8-bit
 * tiles) on a second slot: its last logits as slot 0's at position 7
 * within KV8_STEP_L2, and the part holds half the F16 cache's bytes and
 * a sixteenth more (the scales), as cu_model_kv_bytes_per_pos counts. */
#define KV8_STEP_L2 5e-2
/* The GPU's 8-bit cache against F32 where the CPU has no 8-bit cache to
 * compare with (QK-norm models): the largest mean KL over the 40 steps
 * (Qwen3-0.6B Q8_0 on a T4: 1.86e-2). */
#define KV8_MAX_KL 5e-2

static void kv8(CuDev *d, LoadedModel *M, ThreadPool *tp, const int *toks) {
    enum { P = 40 };
    char err[256] = "";
    int V = M->config.vocab_size;
    const MoEConfig *mc = &M->moe_config;
    int hd = mc->has_qk_norm && mc->attn_head_dim > 0 ? mc->attn_head_dim
                                                      : M->config.dim / M->config.n_heads;
    if (hd % 32) {
        printf("  (head width not a multiple of 32: no 8-bit KV) 8-bit KV comparison skipped\n");
        return;
    }
    /* Absorbed MLA's latent rows stay F16 on the device (part_shape), F32 on the CPU. */
    if (mc->has_mla) {
        printf("  (MLA's latent KV is not 8-bit on either device) 8-bit KV comparison skipped\n");
        return;
    }
    /* A QK-norm model's CPU cache is F32 whatever --kv-type says
     * (kv_strategy), so the GPU's 8-bit cache is scored against the F32 one
     * with a fixed bound there. */
    const int cpu8 = M->state->key_cache != NULL;
    if (!cpu8) printf("  (the CPU keeps F32 KV for this model) 8-bit KV against F32 only\n");
    float *ref = (float *)malloc((size_t)P * V * sizeof(float));
    float *gl = (float *)malloc((size_t)8 * V * sizeof(float));
    int seq[P];
    RunState s8;
    memset(&s8, 0, sizeof(s8));
    KVStrategyOptions o = { 0, 0.0f, KV_TYPE_I8, NULL, 0 };
    kv_strategy_set_options(&o);
    TernaryError se = cpu8 ? run_state_alloc(&s8, &M->config, 64) : TN_OK;
    kv_strategy_set_options(NULL);
    TEST_ASSERT(ref && gl && se == TN_OK && (!cpu8 || s8.kv_type == KV_TYPE_I8),
                "the CPU's 8-bit KV reference state");
    if (!ref || !gl || se != TN_OK) { free(ref); free(gl); run_state_free(&s8); return; }
    double kl_cpu = 0, kl_gpu = 0;
    int agree_cpu = 0, agree_gpu = 0;
    M->state->current_pos = 0;
    for (int p = 0; p < P; p++) {
        seq[p] = p < 8 ? toks[p] : argmax(ref + (size_t)(p - 1) * V, V);
        memcpy(ref + (size_t)p * V,
               transformer_forward(seq[p], p, &M->config, cpu_weights(M), M->state, &M->moe_config,
                                   tp),
               (size_t)V * sizeof(float));
        if (!cpu8) continue;
        const float *c8 =
            transformer_forward(seq[p], p, &M->config, cpu_weights(M), &s8, &M->moe_config, tp);
        kl_cpu += kl_div(ref + (size_t)p * V, c8, V) / P;
        agree_cpu += argmax(c8, V) == argmax(ref + (size_t)p * V, V);
    }
    if (cpu8) run_state_free(&s8);
    setenv("DAVROS_CU_KV", "q8", 1);
    /* Without F16 copies, which change no bits (part 19): with gm's and g's copies, one
     * RTX PRO 4000 had 4.48 GB free for Qwen3-4B Q8_0's 4.41 GB tensor-parallel group below,
     * whose drop in free memory then fell short of its allocations, and no room for the
     * second group. */
    const char *cp_old = getenv("DAVROS_CU_F16_COPIES_MB");
    char cp_keep[32] = "";
    if (cp_old) snprintf(cp_keep, sizeof(cp_keep), "%s", cp_old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                 M->config.n_layers, 2, 64, 8, err, sizeof(err));
    if (cp_old) setenv("DAVROS_CU_F16_COPIES_MB", cp_keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    size_t kvb = cu_model_kv_bytes_per_pos(&M->config, &M->moe_config, 0, M->config.n_layers);
    unsetenv("DAVROS_CU_KV");
    size_t kvb16 = cu_model_kv_bytes_per_pos(&M->config, &M->moe_config, 0, M->config.n_layers);
    TEST_ASSERT(g != NULL && cu_model_kv_q8(g), "upload the model (8-bit KV)");
    TEST_ASSERT(kvb * 32 == kvb16 * 17,
                "8-bit KV: a position takes 17/32 of the F16 cache's bytes");
    if (g) {
        cu_model_set_q8_activations(g, 0);
        for (int p = 0; p < P; p++) {
            int slot = 0;
            unsigned char want = 1;
            TEST_ASSERT(fwd(g, &seq[p], &p, &slot, &want, 1, gl) == 0, "gpu step (8-bit KV)");
            kl_gpu += kl_div(ref + (size_t)p * V, gl, V) / P;
            agree_gpu += argmax(gl, V) == argmax(ref + (size_t)p * V, V);
            if (p == 7) memcpy(gl + (size_t)7 * V, gl, (size_t)V * sizeof(float));
        }
        printf("  8-bit KV cache, %d steps vs F32 KV: GPU mean KL %.2e nats, argmax %d/%d", P,
               kl_gpu, agree_gpu, P);
        if (cpu8) printf("; CPU i8 KV %.2e, %d/%d\n", kl_cpu, agree_cpu, P);
        else printf(" (bound %.0e)\n", KV8_MAX_KL);
        if (cpu8) {
            TEST_ASSERT(kl_gpu <= 2 * kl_cpu + 1e-4,
                        "8-bit KV: GPU within 2x the CPU i8 cache's KL divergence");
            TEST_ASSERT(agree_gpu >= agree_cpu - 2,
                        "8-bit KV: GPU argmax agrees with F32 about as often as the CPU's");
        } else {
            /* Gemma 4's tiny random checkpoint has near flat logits: 4 of 40 argmaxes move at a
             * mean KL of 1e-3 (floki, 2026-12-13), where Qwen3-0.6B's move none at 1.9e-2. */
            const int slack = M->config.v_norm ? 5 : 3;
            TEST_ASSERT(kl_gpu <= KV8_MAX_KL && agree_gpu >= P - slack,
                        "8-bit KV: GPU within KV8_MAX_KL of F32, argmax as F32's but 3 (5: "
                        "Gemma 4)");
        }
        int ps[8], sl[8];
        unsigned char wt[8];
        for (int i = 0; i < 8; i++) {
            ps[i] = i;
            sl[i] = 1;
            wt[i] = i == 7;
        }
        TEST_ASSERT(fwd(g, toks, ps, sl, wt, 8, gl) == 0, "gpu 8-row prompt step (8-bit KV)");
        double e = rel_l2(gl, gl + (size_t)7 * V, V);
        printf("  8-bit KV cache, 8-row prompt step: relative L2 %.2e vs one-row steps "
               "(bound %.0e)\n", e,
               KV8_STEP_L2);
        TEST_ASSERT(e < KV8_STEP_L2 && argmax(gl, V) == argmax(gl + (size_t)7 * V, V),
                    "8-bit KV: a prompt step matches one-row steps");
    } else {
        printf("  %s\n", err);
    }
    /* Parts 12 and 13 on the 8-bit cache: the count covers a part's and
     * each rank's allocations, and tensor parallel matches the one part. */
    if (g) {
        setenv("DAVROS_CU_KV", "q8", 1);
        /* Beside gm and g: a third copy of a 2B model does not fit an 8 GB card. */
        if (room_for_copy(g, "part bytes on the 8-bit KV")) fixed_bytes(d, M);
        const char *dv2 = getenv("DAVROS_CU_DEVICE2");
        const int i0 = cu_dev_index(d);
        tensor_parallel(i0, dv2 ? atoi(dv2) : i0, M, g, seq, 2, 0);
        unsetenv("DAVROS_CU_KV");
    }
    free(ref); free(gl);
    cu_model_free(g);
}

/* Part 10: a device with 16 KiB of shared memory per block
 * (DAVROS_CU_SMEM_LIMIT), which the tensor-core prompt attention (18 KiB
 * at head width 64) does not fit: an 8-row prefill falls back to the one-row kernel and still matches
 * the CPU (ref: its logits at position 7). */
static void small_smem(const LoadedModel *M, const int *toks, const float *ref) {
    char err[256] = "";
    int V = M->config.vocab_size;
    setenv("DAVROS_CU_SMEM_LIMIT", "16384", 1);
    CuDev *d = cu_dev_open(getenv("DAVROS_CU_DEVICE") ? atoi(getenv("DAVROS_CU_DEVICE")) : -1, err, sizeof(err));
    unsetenv("DAVROS_CU_SMEM_LIMIT");
    CuModel *g = d ? cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, M->config.n_layers, 1, 64, 8,
                                     err, sizeof(err)) : NULL;
    float *gl = (float *)malloc((size_t)V * sizeof(float));
    TEST_ASSERT(g && gl, "upload the model (16 KiB shared memory)");
    if (g && gl) {
        int ps[8], sl[8];
        unsigned char wt[8];
        for (int i = 0; i < 8; i++) { ps[i] = i; sl[i] = 0; wt[i] = i == 7; }
        cu_model_set_q8_activations(g, 0);
        TEST_ASSERT(fwd(g, toks, ps, sl, wt, 8, gl) == 0, "8-row prefill with 16 KiB of shared memory");
        TEST_ASSERT(cu_model_run_blocks(g) == 0, "16 KiB shared memory: no prompt run on the tensor-core kernel");
        double e = rel_l2(gl, ref, V);
        printf("  8-row prefill, 16 KiB shared memory (one-row attention): relative L2 %.2e vs the CPU\n", e);
        TEST_ASSERT(e < GEMM_MAX_REL && argmax(gl, V) == argmax(ref, V), "16 KiB shared memory: matches the CPU");
    } else {
        printf("  %s\n", err);
    }
    free(gl);
    cu_model_free(g);
    cu_dev_close(d);
}

/* Part 11: the F16 rounding of cuBLAS inputs saturates as the KV store
 * does: 1e5 and -7e4 become +-65504, not inf. */
static void f16_saturates(void) {
    const float x[4] = { 1e5f, -7e4f, 65504.0f, 1.5f };
    const uint16_t want[4] = { 0x7bff, 0xfbff, 0x7bff, 0x3e00 };
    float *xd = NULL;
    uint16_t *hd = NULL, h[4] = { 0 };
    int ok = cudaMalloc((void **)&xd, sizeof(x)) == cudaSuccess && cudaMalloc((void **)&hd, sizeof(h)) == cudaSuccess &&
             cudaMemcpy(xd, x, sizeof(x), cudaMemcpyHostToDevice) == cudaSuccess && cu_f32_to_f16(NULL, xd, hd, 4) == 0 &&
             cudaMemcpy(h, hd, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess;
    TEST_ASSERT(ok && memcmp(h, want, sizeof(h)) == 0, "cuBLAS inputs above F16's range saturate to +-65504");
    printf("  F16 conversion of 1e5, -7e4: 0x%04x 0x%04x (want 0x7bff 0xfbff)\n", h[0], h[1]);
    cudaFree(xd);
    cudaFree(hd);
}

/* Parts 4 and 5: 24 rows with every row's logits, then a long context. */
static void long_steps(CuModel *gm, LoadedModel *M, ThreadPool *tp, const int *seq, float *gl) {
    int V = M->config.vocab_size;
    int pos24[24], slot24[24];
    unsigned char want24[24];
    for (int i = 0; i < 24; i++) { pos24[i] = i; slot24[i] = 1; want24[i] = 1; }
    TEST_ASSERT(fwd(gm, seq, pos24, slot24, want24, 24, gl) == 0, "gpu 24-row step");
    double e24 = rel_l2(gl + (size_t)23 * V, M->state->logits, V);
    printf("  24-row step (cuBLAS): relative L2 %.2e vs the CPU\n", e24);
    TEST_ASSERT(e24 < GEMM_MAX_REL && argmax(gl + (size_t)23 * V, V) == argmax(M->state->logits, V),
                "24-row step matches the CPU");
    int tk[32], ps[32], s0[32];
    unsigned char wt[32];
    const float *cl = NULL;
    for (int p0 = 24; p0 < 300; p0 += 32) {
        int n = 300 - p0 < 32 ? 300 - p0 : 32;
        for (int i = 0; i < n; i++) {
            tk[i] = 100 + (p0 + i) % 500; ps[i] = p0 + i; s0[i] = 0; wt[i] = i == n - 1;
            cl = cpu_step(M, tp, tk[i], p0 + i);
        }
        TEST_ASSERT(fwd(gm, tk, ps, s0, wt, n, gl) == 0, "gpu long-context step");
    }
    double e5 = rel_l2(gl, cl, V);
    printf("  position 299 after 32-row steps: relative L2 %.2e vs the CPU\n", e5);
    TEST_ASSERT(e5 < GEMM_MAX_REL && argmax(gl, V) == argmax(cl, V), "long context matches the CPU");
    int t = 4649, p = 300, slot = 0;
    unsigned char want = 1;
    TEST_ASSERT(fwd(gm, &t, &p, &slot, &want, 1, gl) == 0, "gpu step at position 300");
    cl = cpu_step(M, tp, t, p);
    double e = max_diff(gl, cl, V);
    printf("  one row at position 300 (split attention): max |logit diff| %.2e of the range\n", e);
    /* The context's KV came from the cuBLAS steps above (F16 activations): its rounding is in
     * the cache, beside the one-row step's own. Gemma 4 (unscaled queries over 512-wide heads)
     * carries it to 3.1e-3 on its tiny random checkpoint against 1.3e-3 with GEMV prompt steps
     * (floki, 2026-12-13); every other model's is under KV16_MAX_DIFF. */
    const double bound = M->config.v_norm ? 2 * KV16_MAX_DIFF : KV16_MAX_DIFF;
    TEST_ASSERT(e <= bound && argmax(gl, V) == argmax(cl, V), "split attention matches the CPU");
}

/* Part 17 (row 5-09, 2026-12-09): vk's part 17 on this module. A sliding window of 20 on every
 * other layer (from layer 0, GPT-OSS's pattern), an output bias on every layer and, where the CPU
 * reference is the wide-head attention (the one that reads them), a sink per head, planted into
 * the test model. A 24-row prompt step (the tensor-core prompt kernel where the device has it)
 * and 16 one-row steps in slot 0, every row's logits against the CPU fed the same tokens (its KV
 * rounded to F16, as the device's). */
static void window_sinks(CuDev *d, LoadedModel *M, ThreadPool *tp, const int *toks) {
    enum { P = 40, PR = 24, WIN = 20 };
    const Config saved = M->config;
    TransformerWeights *ws[2] = { &M->weights, &R };
    const int L = M->config.n_layers, dim = M->config.dim, nh = M->config.n_heads;
    const int V = M->config.vocab_size, sinks = M->moe_config.has_qk_norm;
    if (M->moe_config.has_linear_attn || M->moe_config.has_mla || M->moe_config.sconv_layers) {
        printf("  (Qwen3.5's, MLA's and LFM2's attention take no output bias, sinks or window on "
               "the CPU) sliding window, sinks and output bias skipped\n");
        return;
    }
    float *bias = (float *)malloc((size_t)dim * sizeof(float));
    float *sk = (float *)malloc((size_t)nh * sizeof(float));
    float **bo = (float **)calloc((size_t)L, sizeof(float *));
    float **as = (float **)calloc((size_t)L, sizeof(float *));
    float *gl = (float *)malloc((size_t)P * V * sizeof(float));
    if (!bias || !sk || !bo || !as || !gl) {
        free(bias); free(sk); free(bo); free(as); free(gl);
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
    /* Gemma 4's pattern sets each layer's head width and KV heads: it keeps its own. */
    if (M->moe_config.attn_head_dim_swa <= 0 && M->config.kv_heads_global <= 0)
        M->config.swa_pattern = 2;
    float **keep_bo[2], **keep_as[2];   /* the loader's (calloc'd, freed with the weights) */
    for (int i = 0; i < 2; i++) {
        keep_bo[i] = ws[i]->bo; keep_as[i] = ws[i]->attn_sinks;
        ws[i]->bo = bo;
        if (sinks) ws[i]->attn_sinks = as;
    }
    char err[256] = "";
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                 M->config.n_layers, 1, 64, PR, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model with a sliding window, sinks and an output bias");
    if (g) cu_model_set_q8_activations(g, 0);   /* the f32 path, as parts 1-6 */
    int seq[P], ps[P], sl[P];
    unsigned char wt[P];
    for (int p = 0; p < P; p++) {
        seq[p] = p < 8 ? toks[p] : 100 + (7 * p) % 500; ps[p] = p; sl[p] = 0; wt[p] = 1;
    }
    int ok = g && fwd(g, seq, ps, sl, wt, PR, gl) == 0;
    for (int p = PR; ok && p < P; p++)
        ok = fwd(g, &seq[p], &ps[p], &sl[p], &wt[p], 1, gl + (size_t)p * V) == 0;
    TEST_ASSERT(ok, "gpu steps (sliding window, sinks, output bias)");
    double worst[2] = { 0, 0 };
    int same_top = 1;
    M->state->current_pos = 0;
    for (int p = 0; ok && p < P; p++) {
        const float *c = cpu_step(M, tp, seq[p], p), *a = gl + (size_t)p * V;
        double e = rel_l2(a, c, V);
        if (e > worst[p >= PR]) worst[p >= PR] = e;
        /* A near tie on the CPU's logits may go either way (part 3's rule). */
        if (argmax(a, V) != argmax(c, V) && !near_tie(c, V, argmax(c, V), argmax(a, V))) {
            printf("  position %d: argmax %d vs the CPU's %d (relative L2 %.2e)\n", p,
                   argmax(a, V), argmax(c, V), e);
            same_top = 0;
        }
    }
    double worst_all = worst[0] > worst[1] ? worst[0] : worst[1];
    printf("  sliding window %d (every other layer), output bias%s: worst relative L2 %.2e in "
           "the 24-row step, %.2e in 16 one-row steps, argmax %s\n", WIN, sinks ? ", sinks" : "",
           worst[0], worst[1], same_top ? "same or a near tie" : "differs");
    TEST_ASSERT(ok && worst_all < GEMM_MAX_REL && same_top,
                "sliding window, sinks and output bias: logits match the CPU at every position");
    cu_model_free(g);
    for (int i = 0; i < 2; i++) { ws[i]->bo = keep_bo[i]; ws[i]->attn_sinks = keep_as[i]; }
    M->config = saved;
    free(bias); free(sk); free(bo); free(as); free(gl);
}

/* Row 5-13 (2026-12-21): Granite's logit scale and, where the CPU reference is the wide-head
 * attention (qwen3moe_attention.c, the one that reads the rest, as every Granite, SmolLM3 and
 * Gemma 2 file's is), Granite's residual scale, SmolLM3's NoPE layers (every fourth layer leaves
 * Q and K unrotated) and Gemma 2's attention soft-cap, planted into the test model. An 8-row
 * prompt step and 8 one-row steps against the CPU fed the same tokens one at a time; a device
 * that drops a scale, rotates a NoPE layer or leaves the scores uncapped is far outside the
 * bound. */
static void granite_nope_softcap(CuDev *d, LoadedModel *M, ThreadPool *tp, const int *toks) {
    enum { P = 16, PR = 8 };
    const Config saved = M->config;
    const int V = M->config.vocab_size, wide = M->moe_config.has_qk_norm;
    M->config.logit_scale = 0.25f;
    if (wide) {
        /* A Granite file keeps its own residual scale: 0.5 planted over Granite 3.3's 0.22 left
         * its residual off range (relative L2 9e-3 alone; A10G, 2026-12-22). */
        if (saved.residual_scale <= 0.0f) M->config.residual_scale = 0.5f;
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
    CuModel *g = gl ? cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                      M->config.n_layers, 1, 64, PR, err, sizeof(err)) : NULL;
    TEST_ASSERT(g != NULL, "upload the model with Granite's scales, NoPE layers and the soft-cap");
    if (g) cu_model_set_q8_activations(g, 0);   /* the f32 path, as parts 1-6 */
    int seq[P], ps[P], sl[P];
    unsigned char wt[P];
    for (int p = 0; p < P; p++) { seq[p] = toks[p % 8]; ps[p] = p; sl[p] = 0; wt[p] = 1; }
    int ok = g && fwd(g, seq, ps, sl, wt, PR, gl) == 0;
    for (int p = PR; ok && p < P; p++)
        ok = fwd(g, &seq[p], &ps[p], &sl[p], &wt[p], 1, gl + (size_t)p * V) == 0;
    TEST_ASSERT(ok, "gpu steps (Granite's scales, NoPE layers, soft-cap)");
    double worst = 0;
    int same_top = 1;
    M->state->current_pos = 0;
    for (int p = 0; ok && p < P; p++) {
        const float *c = cpu_step(M, tp, seq[p], p), *a = gl + (size_t)p * V;
        double e = rel_l2(a, c, V);
        if (isnan(e) || e > worst) worst = isnan(worst) ? worst : e;
        if (argmax(a, V) != argmax(c, V) && !near_tie(c, V, argmax(c, V), argmax(a, V)))
            same_top = 0;
    }
    printf("  Granite's logit scale%s: 8-row step and 8 one-row steps, worst relative L2 %.2e "
           "(bound %.0e), argmax %s\n",
           wide ? ", Granite's residual scale, SmolLM3's NoPE layers and Gemma 2's soft-cap" : "",
           worst, GEMM_MAX_REL, same_top ? "same or a near tie" : "differs");
    TEST_ASSERT(ok && worst < GEMM_MAX_REL && same_top,
                "Granite's scales, NoPE layers and the soft-cap: logits match the CPU at every "
                "position");
    cu_model_free(g);
    M->config = saved;
    free(gl);
}

/* Part 14: the MoE split's part, every routed-expert layer's FFN on the
 * host (engine/host_ffn, the CPU's own experts). d may be NULL (no
 * device): only the count is checked. */
static void moe_split(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    int L = c->n_layers, V = c->vocab_size;
    HostFfn h;
    if (host_ffn_init(&h, c, &M->weights, mc, tp, 24, L) != 0) {
        /* Qwen3.5-MoE's and Qwen4's state is in their attention: the host's FFN runs. */
        TEST_ASSERT(!mc->has_linear_attn, "the host runs a linear-attention model's experts");
        printf("  (the host cannot run this model's experts) MoE split skipped\n");
        return;
    }
    const int nh = host_ffn_count(&h);
    const char *why = cu_model_supported_split(c, &M->weights, mc, h.layers);
    if (why) {
        printf("  (the MoE split on " CU_API ": %s) skipped\n", why);
        host_ffn_free(&h);
        return;
    }
    size_t want = cu_model_fixed_bytes(c, &M->weights, mc, 0, L, 2, 320, 24, &h.ffn);
    printf("  MoE split, the FFN of %d of %d layers on the host: %.1f MB counted\n", nh, L,
           (double)want / 1e6);
    TEST_ASSERT(want > 0, "the MoE split's part is counted without its host layers' FFN weights");
    if (!d) {
        printf("  (no " CU_API " device) the MoE split's part skipped\n");
        host_ffn_free(&h);
        return;
    }
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "", err[256] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    const size_t f0 = free_now();
    CuModel *p = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 320, 24, &h.ffn, err,
                                       sizeof(err));
    const size_t f1 = free_now();
    TEST_ASSERT(p != NULL, "the MoE split's part is made");
    if (!p) printf("  %s\n", err);
    /* A recurrent model's split part records nothing to undo drafts from: it refuses an arm,
     * a disarm too (batch_core_spec_refusal's probe; row 5-266). */
    if (p && mc->has_linear_attn)
        TEST_ASSERT(cu_model_seq_arm(p, 0, 0, 0) == -1 && cu_model_seq_arm(p, 0, 4, 2) == -1,
                    "the MoE split part refuses the draft undo (seq_arm)");
    float *gl = (float *)malloc((size_t)V * sizeof(float));
    if (p && gl) {
        want += (size_t)2 * 320 * cu_model_kv_bytes_per_pos(c, mc, 0, L);
        check_part_bytes("MoE split", want, cu_model_device_bytes(p), f0 > f1 ? f0 - f1 : 0,
                         cu_model_arena_unused(p), cu_model_small_allocs(p));
        cu_model_set_q8_activations(p, 0);
        /* Single rows of slot 0 against the CPU's forward pass: the
         * host's experts are the CPU's, attention is the GPU's, so a near
         * tie in the router may move a row (test_backend_split's median
         * bound); the argmax holds at every position. */
        static const int toks[8] = { 1, 504, 3458, 314, 260, 3575, 282, 4649 };
        double e[8];
        int same_top = 0;
        unsigned long long calls0 = h.calls;
        M->state->current_pos = 0;
        printf("  MoE split rows (relative L2 / max diff of the range):");
        for (int pos = 0; pos < 8; pos++) {
            int slot = 0;
            unsigned char w1 = 1;
            e[pos] = 1;
            TEST_ASSERT(fwd(p, &toks[pos], &pos, &slot, &w1, 1, gl) == 0, "a MoE split step");
            const float *cl = cpu_step_with(M, tp, cpu_weights_host_experts(M), toks[pos], pos);
            e[pos] = rel_l2(gl, cl, V);
            printf(" %.1e/%.1e", e[pos], max_diff(gl, cl, V));
            same_top += argmax(gl, V) == argmax(cl, V);
        }
        printf("\n");
        qsort(e, 8, sizeof(e[0]), cmp_double);
        printf("  MoE split single rows vs the CPU: relative L2 median %.2e, worst %.2e; argmax "
               "the same at %d of 8; host called %llu times\n", e[4], e[7], same_top,
               h.calls - calls0);
        TEST_ASSERT(h.calls - calls0 == 8ULL * (unsigned long long)nh,
                    "each step hands each host layer's rows to the host once");
        printf("  MoE split: %llu of %llu segments ended within the device thread's poll\n",
               cu_model_seg_polled(p), 8ULL * (unsigned long long)nh);
        TEST_ASSERT(cu_model_seg_polled(p) > 0,
                    "the device thread polls for a split segment's end before it sleeps");
        TEST_ASSERT(e[4] < SPLIT_MAX_REL,
                    "MoE split single rows: the median row's logits within SPLIT_MAX_REL of "
                    "the CPU");
    }
    free(gl);
    cu_model_free(p);
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    host_ffn_free(&h);
}

/* Part 18, the promise itself (review w8-cu8c-1 F1): a first part of a MoE
 * model without the classifier (whose cuBLAS switch at 8 rows would bound
 * it first), without copies (every dense weight on cu_kq_gemm through 32
 * rows) and with a short context (no attention split), so only the MoE
 * layers bound cu_model_same_kernel_rows(8). Each of its rows 0..7 in a
 * step of every size up to that bound has the bits of an 8-row step. */
static void moe_same_rows(CuDev *d, const LoadedModel *M) {
    enum { R = 32 };
    if (M->weights.q4) {
        printf("  (a Qwen4 part holds every layer) the headless MoE part skipped\n");
        return;
    }
    const Config *c = &M->config;
    const int dim = c->dim;
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "", err[256] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    const MoEConfig *mc = &M->moe_config;
    const int L = c->n_layers;
    CuModel *p = cu_model_create(d, c, &M->weights, mc, 0, L - 1, R, 256, R, err, sizeof(err));
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    float *h8 = (float *)malloc((size_t)8 * dim * sizeof(float));
    float *hn = (float *)malloc((size_t)R * dim * sizeof(float));
    TEST_ASSERT(p && h8 && hn, "MoE: a headless part without copies (32 slots)");
    if (!p || !h8 || !hn) { printf("  %s\n", err); free(h8); free(hn); cu_model_free(p); return; }
    const int S = cu_model_same_kernel_rows(p, 8), G = cu_model_moe_gemm_rows(p);
    /* Decode rows' experts switch to cu_moe_gemm at G rows where the device
     * runs it (record_moe: 8, or more for K-quant experts on 8-bit
     * activations when a step of 8 rows gives each expert few entries), so a
     * step of G rows is past the switch and may grow; a smaller one may not
     * reach it. */
    if (G > 0) {
        const int s1 = cu_model_same_kernel_rows(p, 1);
        printf("  MoE: decode steps take cu_moe_gemm from %d rows; same_kernel_rows(1) = %d\n", G,
               s1);
        TEST_ASSERT(s1 < G && s1 >= (G - 1 < 8 ? G - 1 : 8),
                    "MoE: same_kernel_rows(1) stops below the experts' switch, not before");
    }
    int tk[R], ps[R], sl[R];
    unsigned char wt[R];
    for (int i = 0; i < R; i++) { tk[i] = 1 + (29 * i) % 1000; ps[i] = 0; sl[i] = i; wt[i] = 1; }
    int ok = fwd(p, tk, ps, sl, wt, 8, h8) == 0, worst = 8;
    for (int n = 9; ok && n <= S && n <= R; n++) {
        ok = fwd(p, tk, ps, sl, wt, n, hn) == 0;
        int same = 0;
        for (int i = 0; ok && i < 8; i++)
            same += memcmp(h8 + (size_t)i * dim, hn + (size_t)i * dim, dim * sizeof(float)) == 0;
        if (same < worst) worst = same;
    }
    printf("  MoE, no head, no copies: same_kernel_rows(8) = %d; rows 0..7 of every step up to it: "
           "at worst %d/8 the 8-row step's bits\n", S, worst);
    TEST_ASSERT(ok && worst == 8, "MoE: steps within same_kernel_rows(8) keep the 8-row bits");
    free(h8); free(hn);
    cu_model_free(p);
}

/* Part 20 (row 5-262): a streamed step copies only the experts its rows
 * pick. With the part streaming from 1 row, a 1-row step copies at least
 * one and at most top_k experts a host layer, and its logits have the bits
 * of the same step on the all-device part (the same kernels; an expert the
 * kernels read but the step did not copy would hold another layer's). */
static void moe_streamed_picks(CuDev *d, LoadedModel *M, HostFfn *h) {
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    const int L = c->n_layers, V = c->vocab_size, nh = host_ffn_count(h);
    char err[256] = "";
    h->stream_rows = 1;
    CuModel *s = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 320, 32, &h->ffn, err,
                                       sizeof(err));
    CuModel *a = cu_model_create(d, c, &M->weights, mc, 0, L, 2, 320, 32, err, sizeof(err));
    float *lg = (float *)malloc((size_t)V * sizeof(float));
    float *la = (float *)malloc((size_t)V * sizeof(float));
    TEST_ASSERT(s && a && lg && la && h->stream_rows == 1, "a split part streaming from 1 row");
    if (s && a && lg && la) {
        int t = 1 + 53 % 1000, p = 0, sl = 0;
        unsigned char w = 1;
        const unsigned long long c0 = h->calls;
        TEST_ASSERT(fwd(s, &t, &p, &sl, &w, 1, lg) == 0, "a streamed 1-row step");
        const unsigned long long copied = cu_model_st_copied(s);
        TEST_ASSERT(fwd(a, &t, &p, &sl, &w, 1, la) == 0, "the all-device 1-row step");
        const int same = memcmp(lg, la, (size_t)V * sizeof(float)) == 0;
        printf("  MoE split streamed from 1 row: a 1-row step copied %llu experts over %d host "
               "layers (top %d of %d), host calls %llu, logits %s the all-device part's\n",
               copied, nh, mc->num_experts_per_tok, mc->num_experts, h->calls - c0,
               same ? "the bits of" : "differ from");
        TEST_ASSERT(h->calls == c0, "a streamed 1-row step runs every host layer on the device");
        const unsigned long long most = (unsigned long long)nh * mc->num_experts_per_tok;
        TEST_ASSERT(copied >= (unsigned long long)nh && copied <= most,
                    "a streamed step copies only the experts its rows pick");
        TEST_ASSERT(same, "a streamed 1-row step: the all-device part's bits");
    } else {
        printf("  %s\n", err);
    }
    free(lg); free(la);
    cu_model_free(s);
    cu_model_free(a);
}

/* Part 20 (row 5-223): the MoE split's streamed prompt steps against the
 * all-device part (part 18's), 24-row prompt steps of one slot. */
static void moe_streamed(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    enum { PR = 24 };
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    const int L = c->n_layers, V = c->vocab_size;
    HostFfn h;
    if (host_ffn_init(&h, c, &M->weights, mc, tp, 32, L) != 0) return;
    h.stream_rows = 16;
    const int nh = host_ffn_count(&h);
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "", err[256] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    size_t want = cu_model_fixed_bytes(c, &M->weights, mc, 0, L, 2, 320, 32, &h.ffn);
    const size_t f0 = free_now();
    CuModel *s = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 320, 32, &h.ffn, err,
                                       sizeof(err));
    const size_t f1 = free_now();
    CuModel *a = cu_model_create(d, c, &M->weights, mc, 0, L, 2, 320, 32, err, sizeof(err));
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    float *ls = (float *)malloc((size_t)V * sizeof(float));
    float *la = (float *)malloc((size_t)V * sizeof(float));
    TEST_ASSERT(s && a && ls && la, "the streamed split's part and the all-device part");
    TEST_ASSERT(h.stream_rows == 16, "the split's part streams from the 16 rows asked");
    if (s && a && ls && la) {
        want += (size_t)2 * 320 * cu_model_kv_bytes_per_pos(c, mc, 0, L);
        check_part_bytes("streamed MoE split", want, cu_model_device_bytes(s),
                         f0 > f1 ? f0 - f1 : 0, cu_model_arena_unused(s),
                         cu_model_small_allocs(s));
        int pt[PR], pp[PR], psl[PR];
        unsigned char pw[PR] = { 0 };
        for (int i = 0; i < PR; i++) { pt[i] = 1 + (53 * i) % 1000; pp[i] = i; psl[i] = 0; }
        pw[PR - 1] = 1;
        unsigned long long calls0 = h.calls;
        TEST_ASSERT(fwd(s, pt, pp, psl, pw, PR, ls) == 0, "a streamed 24-row prompt step");
        const unsigned long long streamed_calls = h.calls - calls0;
        TEST_ASSERT(fwd(a, pt, pp, psl, pw, PR, la) == 0, "the all-device 24-row prompt step");
        const int same = memcmp(ls, la, (size_t)V * sizeof(float)) == 0;
        const double e = rel_l2(ls, la, V);
        int t1 = pt[0], p1 = PR, s1 = 1;
        unsigned char w1 = 1;
        calls0 = h.calls;
        TEST_ASSERT(fwd(s, &t1, &p1, &s1, &w1, 1, ls) == 0, "a 1-row step of the split");
        printf("  MoE split streamed from 16 rows: a 24-row prompt step called the host %llu "
               "times, its logits %s the all-device part's (relative L2 %.2e); a 1-row step "
               "called it %llu times\n", streamed_calls, same ? "the bits of" : "differ from",
               e, h.calls - calls0);
        TEST_ASSERT(streamed_calls == 0, "a streamed step runs every host layer on the device");
        TEST_ASSERT(same, "a streamed step: the all-device part's bits");
        TEST_ASSERT(h.calls - calls0 == (unsigned long long)nh,
                    "a step under 16 rows hands each host layer to the host");
    } else {
        printf("  %s\n", err);
    }
    free(ls); free(la);
    cu_model_free(s);
    cu_model_free(a);
    moe_streamed_picks(d, M, &h);
    /* Row 5-259: by default (DV_STREAM_FIXED) the part streams from the
     * device's fixed count for the model, which no timing at create can
     * move: the count, the same on a second part, and not the probe's -1. */
    int got[2] = { -1, -1 };
    unsigned long long probed = 0;   /* the probe times the host's FFN: host_ffn_run calls */
    for (int k = 0; k < 2; k++) {
        h.stream_rows = DV_STREAM_FIXED;
        const unsigned long long c0 = h.calls;
        CuModel *f = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 320, 32, &h.ffn, err,
                                           sizeof(err));
        got[k] = f ? h.stream_rows : -1;
        probed += h.calls - c0;
        cu_model_free(f);
    }
    int gts = 0, width = 0;
    cu_dev_link(d, &gts, &width);
    const int want_rows = cu_stream_rows_link(
        cu_stream_rows_fixed(mc->num_experts, mc->num_experts_per_tok,
                             M->weights.expert_w13_quant_per_layer[0] == GGUF_TYPE_MXFP4,
                             cu_dev_integrated(d)),
        gts, width);
    printf("  MoE split's fixed stream rows: %d and %d (host link %d GT/s x%d: %d), %llu host "
           "FFN runs at create\n", got[0], got[1], gts, width, want_rows, probed);
    TEST_ASSERT(got[0] == want_rows && got[1] == want_rows && probed == 0,
                "the split streams from the device's fixed count, start after start, unmeasured");
    host_ffn_free(&h);
}

static void moe_hot_cache(CuDev *d, LoadedModel *M, ThreadPool *tp);
static void moe_shared_exact(CuDev *d, LoadedModel *M, ThreadPool *tp);

/* Part 21 (row 5-231's CUDA commit): a recurrent model's per-slot state,
 * test_vk_model's part 19 on this module. A state not reset at position 0,
 * a conv history one row off, or a state shared across slots fails it. */
static void recurrent_slots(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    enum { S = 4, P = 23, C = 5 };
    if (!M->moe_config.has_linear_attn && !M->moe_config.sconv_layers) return;
    if (M->moe_config.is_moe && cpu_ref_skips("recurrent slots")) return;
    char err[256] = "";
    const int V = M->config.vocab_size;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                 M->config.n_layers, S, 64, 16, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (recurrent slots)");
    if (g) cu_model_set_q8_activations(g, 0);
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
        ok = fwd(g, tk, ps, sl, wt, n, gl) == 0;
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
        ok = fwd(g, &tok[3][p], &p, &s2, &w1, 1, last + (size_t)2 * V) == 0;
    }
    TEST_ASSERT(ok, "gpu steps (recurrent slots)");
    /* The CPU, each slot's tokens alone from position 0. */
    const int len[S] = { P, k2, k2, k2 };
    const int src[S] = { 0, 1, 3, 3 };
    double worst = 0;
    int same = 1;
    for (int s = 0; ok && s < S; s++) {
        const float *cl = NULL;
        M->state->current_pos = 0;
        for (int p = 0; p < len[s]; p++) cl = cpu_step(M, tp, tok[src[s]][p], p);
        const double e = rel_l2(last + (size_t)s * V, cl, V);
        if (e > worst) worst = e;
        same &= argmax(last + (size_t)s * V, V) == argmax(cl, V);
    }
    /* A MoE model's CPU experts round their activations to 8 bits (part 18's
     * SPLIT_MAX_REL, no argmax: a near tie may part); the planted state bugs
     * sit at 0.2 to 0.7. */
    const int moe = M->moe_config.is_moe;
    printf("  recurrent slots: 4 slots interleaved, a 5-row chunked prompt, a reused slot: "
           "worst relative L2 %.2e vs the CPU, argmax %s\n", worst, same ? "same" : "differs");
    TEST_ASSERT(ok && worst < (moe ? SPLIT_MAX_REL : GEMM_MAX_REL) && (same || moe),
                "each slot's state is its own: interleaved, chunked and reused slots match the "
                "CPU");
    free(gl);
    free(last);
    cu_model_free(g);
}

/* Part 25 (rows 3-113, 5-265): a draft's hidden rows (cu_model_set_taps, end_taps), as the
 * Vulkan module's part 23, with graphs on and off (a graph records the taps' copies). One
 * step of R rows of a prompt with taps of the inputs of layers 1 and n_layers - 1 and the
 * final-normed hidden (DV_TAP_NORM_OUT; Qwen4: its hc streams, DV_TAP_HC_OUT) gives, row by
 * row, the CPU batched forward's taps of the same rows (forward_taps; the normed hidden
 * through row_hidden), within the GPU's tolerance; with the taps set again to none a step
 * keeps none; a tap outside the part is refused. */
static void taps_check(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    enum { R = 6 };
    const Config *c = &M->config;
    const int q4 = M->weights.q4 != NULL, nl = c->n_layers, dim = c->dim;
    if (nl < 3) return;
    if (M->moe_config.is_moe && cpu_ref_skips("taps")) return;
    /* The CPU runs the hybrid stack (LFM2) as one unit, with no taps to compare. */
    if (M->weights.nemo) {
        printf("  (the CPU's hybrid stack has no taps) taps skipped\n");
        return;
    }
    const int wide = q4 ? M->weights.q4->hc * dim : dim;
    char err[256] = "";
    CuModel *g = cu_model_create(d, c, &M->weights, &M->moe_config, 0, c->n_layers, 1, 64, R, err,
                                 sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (taps)");
    if (!g) return;
    cu_model_set_q8_activations(g, 0);   /* the CPU reference's F32 activations */
    const int bad = nl;
    TEST_ASSERT(cu_model_set_taps(g, &bad, 1) == -1, "taps: a layer past the part is refused");
    const int tap[3] = { 1, nl - 1, q4 ? DV_TAP_HC_OUT : DV_TAP_NORM_OUT };
    TEST_ASSERT(cu_model_set_taps(g, tap, 3) == 0, "taps: two layer inputs and the head's");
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
    int ok = gl && gt && ct && cl;
    for (int pass = 0; ok && pass < 2; pass++) {
        cu_model_set_graphs(g, pass == 0);
        ok = fwd(g, tok, ps, sl, wt, R, gl) == 0;
        const float *t = ok ? cu_model_end_taps(g) : NULL;
        ok = ok && t != NULL;
        /* The graphed and the eager steps keep the same taps. */
        if (ok && pass == 0) memcpy(gt, t, (size_t)R * tw * sizeof(float));
        if (ok && pass == 1) ok = memcmp(gt, t, (size_t)R * tw * sizeof(float)) == 0;
    }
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
    double worst = 0, per[3] = { 0, 0, 0 }, med[3] = { 0, 0, 0 };
    for (int j = 0; ok && j < 3; j++) {
        double e[R];
        for (int i = 0; i < R; i++) {
            const size_t at = (size_t)i * tw + (size_t)j * dim;
            e[i] = rel_l2(gt + at, ct + at, j < 2 ? dim : wide);
            if (e[i] > per[j]) per[j] = e[i];
            if (e[i] > worst) worst = e[i];
        }
        qsort(e, R, sizeof(e[0]), cmp_double);
        med[j] = e[R / 2];
    }
    printf("  taps: per tap worst %.2e %.2e %.2e, median %.2e %.2e %.2e\n", per[0], per[1],
           per[2], med[0], med[1], med[2]);
    printf("  taps: %d rows, layers 1 and %d and the %s: worst relative L2 %.2e vs the CPU\n", R,
           nl - 1, q4 ? "hc streams" : "normed hidden", worst);
    /* A MoE model's CPU experts round their activations to 8 bits and a near tie in a
     * router can send one row elsewhere (part 18's median within SPLIT_MAX_REL): on
     * Qwen3-0.9B-A0.6B Q8_0 position 0's normed hidden sits 0.23 from the CPU, as far as
     * that row's logits, while the other rows sit near 2e-2. */
    const double mm = med[0] > med[1] ? (med[0] > med[2] ? med[0] : med[2])
                                      : (med[1] > med[2] ? med[1] : med[2]);
    TEST_ASSERT(ok && (M->moe_config.is_moe ? mm < SPLIT_MAX_REL : worst < 2e-2),
                "taps: each row's hidden rows are the CPU's, graphed or not");
    ok = cu_model_set_taps(g, NULL, 0) == 0 && fwd(g, tok, ps, sl, wt, 1, gl) == 0;
    TEST_ASSERT(ok && cu_model_end_taps(g) == NULL, "taps: none set, none kept");
    run_state_free_model(&s, c, &M->moe_config);
    spec_batch_scratch_free(&sb);
    free(gl); free(gt); free(ct); free(cl);
    cu_model_free(g);
}

/* Part 24 (row 3-134): a DFlash draft on the part's device (DAVROS_TEST_DFLASH, a draft for
 * the test's model). A step of R rows keeps the draft's taps; cu_model_draft_ctx writes the
 * context rows of rows 1, 3 and 4 (the rows a verify kept) into slot 1 at positions 0..2, and
 * every draft layer's K and V there match dflash_inject's from the CPU's taps of the same
 * rows within F16's rounding and the GPU-CPU distance. A planted BF16 weight past F16's range
 * saturates and is counted. */
static void dflash_draft(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    enum { R = 8, NK = 3, NS = 2 };
    const char *path = getenv("DAVROS_TEST_DFLASH");
    if (!path) {
        printf("  (no DAVROS_TEST_DFLASH) the device's DFlash draft skipped\n");
        return;
    }
    const Config *c = &M->config;
    static LoadedModel D;
    int ok = load_gguf_model(&D, path, false, 64, tp, false) == TN_OK && D.weights.dflash &&
             dflash_check(&D.config, &D.weights, c) == NULL;
    TEST_ASSERT(ok, "load the DFlash draft for the model");
    if (!ok) return;
    const struct DflashWeights *df = D.weights.dflash;
    TransformerWeights bw;
    dflash_bind(&bw, &D.weights, &M->weights);
    const int hd = D.moe_config.attn_head_dim > 0 ? D.moe_config.attn_head_dim
                                                  : D.config.dim / D.config.n_heads;
    char err[256] = "";
    CuModel *g = cu_model_create_draft(d, c, &M->weights, &M->moe_config, 0, c->n_layers, NS, 64,
                                       R, NULL, NULL, &D.config, &bw, &D.moe_config, err,
                                       sizeof(err));
    ok = g != NULL;
    if (!ok) printf("  %s\n", err);
    TEST_ASSERT(ok, "the DFlash draft goes on the part");
    TEST_ASSERT(!ok || cu_model_bf16_saturated(g) == 0,
                "z-lab's draft has no BF16 weight past F16's range");
    cu_model_set_q8_activations(g, 0);   /* the CPU reference's F32 activations */
    const int tdim = c->dim, wide = df->n_taps * tdim;
    ok = ok && cu_model_set_taps(g, df->tap_layer, df->n_taps) == 0;
    int tok[R], ps[R], sl[R];
    unsigned char wt[R];
    for (int i = 0; i < R; i++) {
        tok[i] = 5 + (31 * i + 7) % 900; ps[i] = i; sl[i] = 0; wt[i] = i == R - 1;
    }
    float *gl = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    ok = ok && gl && fwd(g, tok, ps, sl, wt, R, gl) == 0;
    const int keep[NK] = { 1, 3, 4 }, kp[NK] = { 0, 1, 2 }, ks[NK] = { 1, 1, 1 };
    ok = ok && cu_model_draft_ctx(g, keep, kp, ks, NK) == 0;
    /* The draft holds NS blocks' rows, or R if more (draft_rows()).  Lists of one row more, each
     * entry valid, into slot 0, which nothing below reads: all but the last row are taken, so
     * only the count can refuse the whole. */
    const int most = NS * df->block_size > R ? NS * df->block_size : R, N = most + 1;
    int *cx = (int *)malloc(3 * (size_t)N * sizeof(int));
    for (int k = 0; cx && k < N; k++) {
        cx[k] = k % R; cx[N + k] = k % 64; cx[2 * N + k] = 0;
    }
    ok = ok && cx;
    TEST_ASSERT(ok && cu_model_draft_ctx(g, cx, cx + N, cx + 2 * N, most) == 0,
                "draft context: as many rows as the draft holds are taken");
    TEST_ASSERT(ok && cu_model_draft_ctx(g, cx, cx + N, cx + 2 * N, N) == -1,
                "draft context: one row more than the draft holds is refused");
    free(cx);
    /* The CPU: the same rows' taps (transformer_forward_multi_ex), then dflash_inject of the
     * kept rows into a draft state. */
    RunState s, ds;
    SpecBatchScratch sb, dsb;
    memset(&s, 0, sizeof(s)); memset(&ds, 0, sizeof(ds));
    memset(&sb, 0, sizeof(sb)); memset(&dsb, 0, sizeof(dsb));
    float *taps = (float *)malloc((size_t)R * wide * sizeof(float));
    float *cl = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    ok = ok && taps && cl && run_state_alloc_model(&s, c, &M->moe_config, 64) == TN_OK &&
         spec_batch_scratch_alloc(&sb, c, R) == TN_OK &&
         run_state_alloc_model(&ds, &D.config, &D.moe_config, 64) == TN_OK &&
         spec_batch_scratch_alloc(&dsb, &D.config, NK) == TN_OK;
    if (ok) {
        sw_init(&s.sw, 64, 0);
        sw_init(&ds.sw, 64, 0);
        RunState *st[R], *dst[NK];
        for (int i = 0; i < R; i++) st[i] = &s;
        for (int i = 0; i < NK; i++) dst[i] = &ds;
        sb.tap_layer = df->tap_layer;
        sb.n_taps = df->n_taps;
        sb.tap_out = taps;
        ok = transformer_forward_multi_ex(tok, ps, st, R, wt, c, cpu_weights(M), &sb,
                                          &M->moe_config, tp, cl) == TN_OK;
        sb.tap_out = NULL;
        for (int k = 0; ok && k < NK; k++)
            memmove(taps + (size_t)k * wide, taps + (size_t)keep[k] * wide,
                    (size_t)wide * sizeof(float));
        ok = ok && dflash_inject(taps, tdim, kp, dst, NK, &dsb, &D.config, &bw, &D.moe_config,
                                 tp) == TN_OK;
    }
    const int nkv = D.config.n_kv_heads, kvw = nkv * hd;
    float gk[1024], gv[1024], ck[1024], cv[1024];
    double worst = 0;
    for (int l = 0; ok && l < D.config.n_layers; l++)
        for (int k = 0; ok && k < NK; k++) {
            ok = kvw <= 1024 && cu_model_draft_kv(g, 1, l, kp[k], gk, gv) == 0;
            for (int h = 0; ok && h < nkv; h++) {
                const size_t at = ((size_t)h * (size_t)ds.max_seq_len + (size_t)kp[k]) * hd;
                memcpy(ck + h * hd, ds.qwen3moe_key_cache[l] + at, (size_t)hd * sizeof(float));
                memcpy(cv + h * hd, ds.qwen3moe_value_cache[l] + at, (size_t)hd * sizeof(float));
            }
            const double ek = ok ? rel_l2(gk, ck, kvw) : 1, ev = ok ? rel_l2(gv, cv, kvw) : 1;
            if (ek > worst) worst = ek;
            if (ev > worst) worst = ev;
        }
    printf("  DFlash draft: %d layers, %d context rows: K/V worst relative L2 %.2e vs the CPU\n",
           D.config.n_layers, NK, worst);
    TEST_ASSERT(ok && worst < 2e-2, "draft context: the device's draft KV is dflash_inject's");
    /* The block after the context: the anchor at position NK of slot 1, through the draft
     * and the head; each row's logits against dflash_propose's, and the device's argmax
     * where the CPU's top two logits are more than 1% of the row's largest apart. */
    const int B = df->block_size, V = c->vocab_size, anchor = 1234, p0 = NK, s1 = 1;
    const int want = B - 1;
    float *glo = (float *)malloc((size_t)want * V * sizeof(float));
    float *clo = (float *)malloc((size_t)want * V * sizeof(float));
    int gid[64], cid[64];
    SpecBatchScratch bsb;
    memset(&bsb, 0, sizeof(bsb));
    ok = ok && glo && clo && want <= 64 && spec_batch_scratch_alloc(&bsb, &D.config, B) == TN_OK;
    if (ok) {
        RunState *bst[1] = { &ds };
        run_state_kv_reserve(&ds, &D.config, p0 + B);
        ok = dflash_propose(&anchor, &p0, &want, bst, 1, &bsb, &D.config, &bw, &D.moe_config, tp,
                            clo, cid) == TN_OK &&
             cu_model_draft_block(g, &anchor, &p0, &s1, &want, 1, 0, NULL, glo) == want &&
             cu_model_draft_block(g, &anchor, &p0, &s1, &want, 1, 1, gid, NULL) == want;
    }
    double bworst = 0;
    int compared = 0, same = 0;
    for (int j = 0; ok && j < want; j++) {
        const float *cr = clo + (size_t)j * V;
        const double e = rel_l2(glo + (size_t)j * V, cr, V);
        if (e > bworst) bworst = e;
        float top = -INFINITY, second = -INFINITY, amax = 0;
        for (int i = 0; i < V; i++) {
            if (cr[i] > top) { second = top; top = cr[i]; }
            else if (cr[i] > second) second = cr[i];
            if (fabsf(cr[i]) > amax) amax = fabsf(cr[i]);
        }
        if (top - second > 1e-2f * amax) {
            compared++;
            same += gid[j] == cid[j];
        }
    }
    printf("  DFlash draft: block of %d, logits worst relative L2 %.2e vs the CPU; argmax "
           "%d of %d clear rows the CPU's\n", B, bworst, same, compared);
    TEST_ASSERT(ok && bworst < 2e-2, "draft block: each row's logits are dflash_propose's");
    TEST_ASSERT(ok && compared > 0 && same == compared,
                "draft block: the device's drafts are the CPU's where the margin is clear");
    spec_batch_scratch_free(&bsb);
    free(glo); free(clo);
    run_state_free_model(&s, c, &M->moe_config);
    run_state_free_model(&ds, &D.config, &D.moe_config);
    spec_batch_scratch_free(&sb);
    spec_batch_scratch_free(&dsb);
    free(taps); free(cl); free(gl);
    cu_model_free(g);
    /* A planted BF16 value past F16's range in the first layer's wq (a copy: the file is
     * mapped read-only) saturates on a part of its own and is counted. */
    const size_t qn = (size_t)D.config.dim * (size_t)D.config.n_heads * (size_t)hd;
    uint16_t *wq0 = bw.wq_type[0] == WEIGHT_TYPE_BF16 ? (uint16_t *)malloc(qn * 2) : NULL;
    if (wq0) {
        memcpy(wq0, bw.wq[0], qn * 2);
        wq0[7] = 0x4789;   /* 70144 in BF16 */
        bw.wq[0] = (tn_i8 *)(void *)wq0;
        g = cu_model_create_draft(d, c, &M->weights, &M->moe_config, 0, c->n_layers, 1, 64, R,
                                  NULL, NULL, &D.config, &bw, &D.moe_config, err, sizeof(err));
        ok = g != NULL;
        TEST_ASSERT(ok && cu_model_bf16_saturated(g) == 1,
                    "a BF16 draft weight past F16's range saturates, counted");
        cu_model_free(g);
        free(wq0);
    }
    loaded_model_free(&D);
}

/* Part 23 (row 5-260): a recurrent model's draft undo (cu_model_seq_arm, seq_settle), as the
 * Vulkan module's part 21. Slot 0 reads a P-token prompt, then one step runs its decode row
 * and D draft rows, armed; settle keeps `keep` of them. The next step (one more token on slot
 * 0) must give the logits slot 1 gives after the same prompt and then, in one step of the same
 * 1 + D rows (slot 2's fill the rest), the decode token and the kept drafts: the undo leaves
 * the state of the rows kept, the conv history included. keep D settles nothing. Bit for
 * bit: the kept rows run in as many rows as the armed step's, since a step of fewer may take
 * other kernels (against a 1 + keep row step the tiny qwen4exp Q8_0 sat 1.02e-3 from it at
 * keep 2 on an A10G and on sm_120; row 1-72).
 * Qwen4 runs P 12 and D 8, so its n-gram conv ring (10 rows) and token ring (8), by position,
 * take the rejected drafts' entries over the ones the next rows read. Each keep runs with
 * graphs on and off (an armed step's graph lists its copies on the device). Last, a settle
 * that must replay a step that took no snapshot fails (-1). */
static void draft_undo(CuDev *d, LoadedModel *M) {
    const int q4 = M->weights.q4 != NULL, P = q4 ? 12 : 6, D = q4 ? 8 : 3;
    if (!M->moe_config.has_linear_attn) return;
    char err[256] = "";
    const int V = M->config.vocab_size;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                 M->config.n_layers, 3, 64, 16, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (draft undo)");
    if (g) cu_model_set_q8_activations(g, 0);
    float *a = (float *)malloc((size_t)16 * V * sizeof(float));
    float *b = (float *)malloc((size_t)16 * V * sizeof(float));
    int ok = g && a && b, tok[12 + 8 + 2];
    for (int i = 0; i < P + D + 2; i++) tok[i] = 3 + (57 * i + 11) % 7000;
    double worst = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (g) cu_model_set_graphs(g, pass == 0);
        for (int keep = 0; ok && keep <= D; keep = keep < 2 ? keep + 1 : keep < D ? D : D + 1) {
            int ps[16], sl[16];
            unsigned char wt[16];
            /* Slot 0: the prompt, then its decode row and D drafts in one step, armed. */
            for (int i = 0; i < P; i++) { ps[i] = i; sl[i] = 0; wt[i] = i == P - 1; }
            ok = fwd(g, tok, ps, sl, wt, P, a) == 0;
            ok = ok && cu_model_seq_arm(g, 0, P + 1, D) == 0;
            for (int i = 0; i <= D; i++) { ps[i] = P + i; sl[i] = 0; wt[i] = 1; }
            ok = ok && fwd(g, tok + P, ps, sl, wt, 1 + D, a) == 0;
            ok = ok && cu_model_seq_settle(g, 0, keep) == 0;
            /* The row after the kept ones, on slot 0 ... */
            int t = tok[P + 1 + keep] ^ 1, p = P + 1 + keep, s0 = 0, s1 = 1;
            unsigned char w1 = 1;
            ok = ok && fwd(g, &t, &p, &s0, &w1, 1, a) == 0;
            /* ... and on slot 1 without drafts armed: its decode row and the kept drafts in a
             * step of the same 1 + D rows, the rest slot 2's (from position 0), so they run
             * the kernels slot 0's armed step ran. */
            for (int i = 0; i < P; i++) { ps[i] = i; sl[i] = 1; wt[i] = i == P - 1; }
            ok = ok && fwd(g, tok, ps, sl, wt, P, b) == 0;
            int tk[16];
            for (int i = 0; i <= D; i++) {
                const int kept = i <= keep;
                tk[i] = tok[kept ? P + i : i - keep - 1];
                ps[i] = kept ? P + i : i - keep - 1;
                sl[i] = kept ? 1 : 2;
                wt[i] = 1;
            }
            ok = ok && fwd(g, tk, ps, sl, wt, 1 + D, b) == 0;
            ok = ok && fwd(g, &t, &p, &s1, &w1, 1, b) == 0;
            const double e = ok ? rel_l2(a, b, V) : 1.0;
            if (e > worst) worst = e;
            printf("  draft undo (graphs %s): %d drafts, %d kept: next step relative L2 %.2e vs "
                   "a slot fed the kept rows in a step of as many rows\n",
                   pass == 0 ? "on" : "off", D, keep, e);
        }
    }
    if (g) cu_model_set_graphs(g, 1);
    TEST_ASSERT(ok && worst == 0.0,
                "draft undo: the state after settle is the kept rows' (each keep, graphs on and "
                "off)");
    /* Slot 0 armed with drafts its next step does not hold (the step runs one row elsewhere):
     * no snapshot, so a settle that keeps fewer must refuse rather than replay. */
    int t0 = tok[0], p0 = 0, s0 = 0;
    unsigned char w0 = 1;
    int fail_ok = g && cu_model_seq_arm(g, 0, P + 1, D) == 0 &&
                  fwd(g, &t0, &p0, &s0, &w0, 1, a) == 0 && cu_model_seq_settle(g, 0, 0) == -1;
    TEST_ASSERT(fail_ok, "draft undo: settling a slot its step took no snapshot of fails");
    TEST_ASSERT(g && cu_model_seq_arm(g, 3, 0, 0) == -1 && cu_model_seq_arm(g, 0, 1, 9) == -1,
                "draft undo: a slot out of range or more than 8 drafts is refused");
    free(a);
    free(b);
    cu_model_free(g);
}

/* Part 24 (row 5-272): a part whose max_rows is not a multiple of 4. Its meta block's float
 * rows after the int section (Qwen4's n-gram rows, Gemma 4's token rows) must stay 16-byte
 * aligned, since the kernels read them as float4: at 7 ints a row they were not at 5 or 6
 * rows, and the first step lost the device. A part of max_rows R (5, then 6) runs a 6-token
 * prompt in R-row steps (the last one short), then one decode row, and gives a part of 8
 * rows' logits for the same steps bit for bit: a step's kernels follow its own row count. */
static void odd_rows(CuDev *d, LoadedModel *M) {
    enum { P = 6 };
    if (!M->weights.q4 && !M->weights.g4) return;
    char err[256] = "";
    const int V = M->config.vocab_size;
    float *a = (float *)malloc((size_t)P * V * sizeof(float));
    float *b = (float *)malloc((size_t)P * V * sizeof(float));
    int tok[P + 1];
    for (int i = 0; i <= P; i++) tok[i] = 3 + (41 * i + 5) % 5000;
    for (int R = 5; a && b && R <= 6; R++) {
        CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                     M->config.n_layers, 1, 32, R, err, sizeof(err));
        CuModel *g8 = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0,
                                      M->config.n_layers, 1, 32, 8, err, sizeof(err));
        int ok = g && g8;
        if (ok) { cu_model_set_q8_activations(g, 0); cu_model_set_q8_activations(g8, 0); }
        int same = 1;
        for (int p0 = 0; ok && p0 <= P; p0 += R) {
            const int n = p0 < P ? (P - p0 < R ? P - p0 : R) : 1;
            int ps[8], sl[8];
            unsigned char wt[8];
            for (int i = 0; i < n; i++) { ps[i] = p0 + i; sl[i] = 0; wt[i] = 1; }
            ok = fwd(g, tok + p0, ps, sl, wt, n, a) == 0 &&
                 fwd(g8, tok + p0, ps, sl, wt, n, b) == 0;
            same &= ok && memcmp(a, b, (size_t)n * V * sizeof(float)) == 0;
            if (p0 >= P) break;
        }
        printf("  max_rows %d: steps %s, logits %s a part of 8 rows'\n", R, ok ? "ran" : "FAILED",
               same ? "bit-identical to" : "differ from");
        TEST_ASSERT(ok && same, "a part whose max_rows is not a multiple of 4 runs its steps");
        cu_model_free(g);
        cu_model_free(g8);
    }
    free(a);
    free(b);
}

/* Part 22 (row 5-231's QSA commit): Qwen4's sparse attention past the
 * indexer's budget (a model whose top_k is small, e.g. the tiny qwen4exp
 * made with top_k 32: sparse from position 35). P tokens in 7-row steps,
 * then 4 one-row steps, slot 1, every row wanting logits, so every row
 * takes the decode rows' kernels. A pick is discrete: with the prompt
 * rows' kernels (F16 inputs, the expert GEMM among them) the dense rows
 * stay 3e-3 from the CPU, but on the tiny model's random weights that
 * flips near-tie blocks and the sparse rows land 2e-2 to 4e-2 away
 * (test_cu_ops's qsa_parts checks the picks on equal inputs, the real
 * model's KL the prompt rows). Each step's last row's logits against the
 * CPU fed the same tokens (qwen4_qsa on its side), and the last step's
 * picks: top_k cells and the tail, ascending and visible. A pick off by
 * one block, the tail dropped
 * or a pooled key rotated at the wrong cell moves the logits past
 * GEMM_MAX_REL (0.2 to 0.3 on the tiny model). */
static void qsa_sparse(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    enum { P = 90, C = 7 };
    const MoEConfig *mc = &M->moe_config;
    if (!M->weights.q4 || mc->qsa_ratio <= 0 || (mc->qsa_top_k / mc->qsa_ratio + 1) *
                                                         mc->qsa_ratio > P - 10) {
        printf("  (no indexer whose budget a %d-token prompt passes) part 22 skipped\n", P);
        return;
    }
    if (mc->is_moe && cpu_ref_skips("part 22")) return;
    char err[256] = "";
    const int V = M->config.vocab_size;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, mc, 0, M->config.n_layers, 2, 128, 16,
                                 err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (sparse attention)");
    if (!g) { printf("  %s\n", err); return; }
    cu_model_set_q8_activations(g, 0);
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
        ok = fwd(g, &tok[p0], ps, sl, wt, c, gl) == 0;
        if (ok) memmove(gl, gl + (size_t)(c - 1) * V, (size_t)V * sizeof(float));
        for (int i = 0; ok && i < c; i++) cl = cpu_step(M, tp, tok[p0 + i], p0 + i);
        const int last = p0 + c - 1;
        if (ok && last >= from) {
            const double e = rel_l2(gl, cl, V);
            if (e > worst) worst = e;
            same &= argmax(gl, V) == argmax(cl, V);
        } else if (ok) {
            const double e = rel_l2(gl, cl, V);   /* below the budget: the dense attention's */
            if (e > dense) dense = e;
        }
        p0 += c;
    }
    int sel[1 << 12], nsel[1] = { 0 }, stride = 0, order = 1;
    ok = ok && cu_model_qsa_sel(g, 1, sel, nsel, &stride) == 0 && stride <= (int)(sizeof(sel) / 4);
    const int pos = P + 3, tail = (pos + 1) % mc->qsa_ratio;
    for (int i = 1; ok && i < nsel[0]; i++) order &= sel[i] > sel[i - 1] && sel[i] <= pos;
    printf("  sparse attention past the budget (top_k %d, ratio %d, positions to %d): worst "
           "relative L2 %.2e vs the CPU (below the budget %.2e), argmax %s; the last row picked "
           "%d cells\n", mc->qsa_top_k, mc->qsa_ratio, pos, worst, dense,
           same ? "same" : "differs", nsel[0]);

    TEST_ASSERT(ok, "gpu steps (sparse attention)");
    TEST_ASSERT(nsel[0] == mc->qsa_top_k + tail && order,
                "the last row picks top_k cells and its tail, ascending and visible");
    TEST_ASSERT(worst < GEMM_MAX_REL && same, "sparse attention matches the CPU past the budget");
    free(gl);
    cu_model_free(g);
}

/* Part 18: a MoE model on the device alone, its routed experts on the
 * expert kernels (row 5-18): cu_model_fixed_bytes plus the KV covers the
 * part as in part 12 (without copies); 8 single rows of slot 0 against the
 * CPU's forward pass, the median within SPLIT_MAX_REL (a near tie in the
 * router may move a row, as part 14) and the argmax kept at every row whose
 * top two logits are not a near tie, at least 3 such rows; then
 * S = cu_model_same_kernel_rows(1) slots in S-row steps against each slot in
 * 1-row steps, on F32 and on 8-bit activations, the same bits: an entry's
 * expert result does not depend on the step's other rows, the router runs
 * the GEMV at every row count, and the experts switch kernels at
 * cu_model_moe_gemm_rows, which same_kernel_rows reports. */
static void moe_device(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    enum { S_MAX = 16, P = 6 };
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    int L = c->n_layers, V = c->vocab_size;
    const char *why = cu_model_supported(c, &M->weights, mc);
    if (why) {
        printf("  (the experts on " CU_API ": %s) part 18 skipped\n", why);
        return;
    }
    const char *old = getenv("DAVROS_CU_F16_COPIES_MB");
    char keep[32] = "", err[256] = "";
    if (old) snprintf(keep, sizeof(keep), "%s", old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    /* 32 rows a step: part 18's 24-row prompt step. */
    size_t want = cu_model_fixed_bytes(c, &M->weights, mc, 0, L, S_MAX, 320, 32, NULL);
    const size_t f0 = free_now();
    CuModel *p = cu_model_create(d, c, &M->weights, mc, 0, L, S_MAX, 320, 32, err, sizeof(err));
    const size_t f1 = free_now();
    if (old) setenv("DAVROS_CU_F16_COPIES_MB", keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    TEST_ASSERT(p != NULL, "a MoE model's part with its experts on the device");
    float *gl = (float *)malloc((size_t)S_MAX * P * V * sizeof(float));
    float *one = (float *)malloc((size_t)V * sizeof(float));
    float *f32 = (float *)malloc((size_t)V * sizeof(float));
    if (!p || !gl || !one || !f32) {
        printf("  %s\n", err);
        free(gl); free(one); free(f32); cu_model_free(p);
        return;
    }
    want += (size_t)S_MAX * 320 * cu_model_kv_bytes_per_pos(c, mc, 0, L);
    check_part_bytes("MoE on the device", want, cu_model_device_bytes(p), f0 > f1 ? f0 - f1 : 0,
                     cu_model_arena_unused(p), cu_model_small_allocs(p));
    cu_model_set_q8_activations(p, 0);
    if (!cpu_ref_skips("part 18's rows against the CPU")) {
        static const int toks[8] = { 1, 504, 3458, 314, 260, 3575, 282, 4649 };
        double e[8];
        int same_top = 0, clear = 0, clear_same = 0;
        M->state->current_pos = 0;
        for (int pos = 0; pos < 8; pos++) {
            int slot = 0;
            unsigned char w1 = 1;
            TEST_ASSERT(fwd(p, &toks[pos], &pos, &slot, &w1, 1, one) == 0,
                        "a MoE step on the device");
            const float *cl = cpu_step(M, tp, toks[pos], pos);
            e[pos] = rel_l2(one, cl, V);
            same_top += argmax(one, V) == argmax(cl, V);
            /* A row whose CPU top two are farther apart than SPLIT_MAX_REL of
             * its logits' RMS (the error the median bound accepts, spread over
             * every logit) must keep its argmax; a closer pair may part. */
            const int top = argmax(cl, V);
            double ss = 0, second = -1e30;
            for (int i = 0; i < V; i++) {
                ss += (double)cl[i] * cl[i];
                if (i != top && cl[i] > second) second = cl[i];
            }
            if (cl[top] - second > SPLIT_MAX_REL * sqrt(ss / V)) {
                clear++;
                clear_same += argmax(one, V) == top;
            }
        }
        qsort(e, 8, sizeof(e[0]), cmp_double);
        printf("  MoE on the device, single rows vs the CPU: relative L2 median %.2e, worst %.2e; "
               "argmax the same at %d of 8 (%d of the %d without a near tie)\n", e[4], e[7],
               same_top, clear_same, clear);
        TEST_ASSERT(e[4] < SPLIT_MAX_REL,
                    "MoE on the device: the median row within SPLIT_MAX_REL");
        TEST_ASSERT(clear >= 3 && clear_same == clear,
                    "MoE on the device: the CPU's argmax at every row without a near tie, "
                    "3 or more");
    }
    int tk[S_MAX], ps[S_MAX], sl[S_MAX];
    unsigned char wt[S_MAX];
    /* With F32 activations, then on 8-bit ones (the default: K-quant
     * experts on cu_moe_gemv_kq8). The second pass rewrites each slot's
     * positions 0 .. P - 1 from the start. */
    for (int q8 = 0; q8 < 2; q8++) {
        cu_model_set_q8_activations(p, q8);
        int S = cu_model_same_kernel_rows(p, 1);
        if (S > S_MAX) S = S_MAX;   /* the slots */
        TEST_ASSERT(S >= 1 && S <= S_MAX,
                    "MoE on the device: same_kernel_rows within the part's rows");
        /* Where a step of 8 decode rows gives each expert few entries, it
         * stays on cu_moe_gemv_kq8 (cu_moe_gemm_from), so the experts leave S
         * at 8 or more (other weights may stop it there) and the steps below
         * hold an 8-row step to the 1-row steps' bits. */
        if (cu_model_moe_gemm_rows(p) > CU_MOE_GEMM_ROWS)
            TEST_ASSERT(S >= CU_MOE_GEMM_ROWS,
                        "MoE on the device: 8-row decode steps keep the experts' GEMV");
        for (int q = 0; q < P; q++) {
            for (int s = 0; s < S; s++) {
                tk[s] = 1 + (37 * s + 11 * q) % 1000; ps[s] = q; sl[s] = s; wt[s] = 1;
            }
            TEST_ASSERT(fwd(p, tk, ps, sl, wt, S, gl + (size_t)q * S * V) == 0,
                        "an S-row MoE step");
        }
        int exact = 0;
        for (int s = 0; s < S; s++)
            for (int q = 0; q < P; q++) {
                int t = 1 + (37 * s + 11 * q) % 1000;
                unsigned char w1 = 1;
                TEST_ASSERT(fwd(p, &t, &q, &s, &w1, 1, one) == 0, "a 1-row MoE step");
                exact += memcmp(one, gl + ((size_t)q * S + s) * V, (size_t)V * sizeof(float)) == 0;
            }
        printf("  MoE on the device, %s activations: %d-row vs 1-row steps, %d/%d bit-identical\n",
               q8 ? "8-bit" : "F32", S, exact, S * P);
        TEST_ASSERT(exact == S * P, "MoE on the device: S-row and 1-row steps give the same bits");
        /* The last 1-row step of each pass: the 8-bit pass must run its own
         * kernels, not the F32 pass's recorded graphs. */
        if (q8) {
            TEST_ASSERT(memcmp(one, f32, (size_t)V * sizeof(float)) != 0,
                        "MoE on the device: the 8-bit pass runs 8-bit kernels");
            /* Rows that agree with each other can all be wrong (a stale m->xq): about 12 nats
             * then, 0.001 for the rounding alone. */
            const double kl = kl_div(f32, one, V);
            printf("  MoE on the device, 8-bit activations vs F32: KL %.2e nats\n", kl);
            TEST_ASSERT(kl < 0.1, "MoE on the device: the 8-bit pass stays near the F32 one");
        } else {
            memcpy(f32, one, (size_t)V * sizeof(float));
        }
    }
    cu_model_set_q8_activations(p, 0);
    /* A 24-row prompt step takes the experts on tensor cores (cu_moe_gemm)
     * where it can: its last row within GEMM_MAX_REL of 24 one-row steps
     * (cu_moe_gemv) of the same prompt into another slot. */
    {
        enum { PR = 24 };
        int pt[PR], pp[PR], psl[PR];
        unsigned char pw[PR] = { 0 };
        float *lp = (float *)malloc((size_t)V * sizeof(float));
        for (int i = 0; i < PR; i++) { pt[i] = 1 + (53 * i) % 1000; pp[i] = i; psl[i] = 0; }
        pw[PR - 1] = 1;
        TEST_ASSERT(lp && fwd(p, pt, pp, psl, pw, PR, lp) == 0, "a 24-row MoE prompt step");
        for (int i = 0; lp && i < PR; i++) {
            int sl1 = 1;
            unsigned char w1 = i == PR - 1;
            TEST_ASSERT(fwd(p, &pt[i], &pp[i], &sl1, &w1, 1, one) == 0, "a 1-row MoE prompt step");
        }
        double e = lp ? rel_l2(lp, one, V) : 1.0;
        printf("  MoE on the device: 24-row prompt step vs one-row steps, relative L2 %.2e\n", e);
        TEST_ASSERT(e < GEMM_MAX_REL, "MoE prompt step: within GEMM_MAX_REL of one-row steps");
        free(lp);
    }
    free(gl); free(one); free(f32);
    cu_model_free(p);
    moe_same_rows(d, M);
    /* shortcut: Gemma 4's dense branch beside its experts does not stream (cu_model.c
     * st_layout). */
    if (M->weights.g4 && M->weights.g4->router_scale)
        printf("  (Gemma 4's experts do not stream yet) part 20 skipped\n");
    else
        moe_streamed(d, M, tp);
    moe_hot_cache(d, M, tp);
    moe_shared_exact(d, M, tp);
}

/* Part 26 (row 5-305): the host layers' shared experts on the GPU with the
 * host's bits. A split part with every MoE layer on the host whose shared
 * experts are Q8_0 (Qwen3.5/3.6-MoE, the Q8_0 q2mtiny) runs them on the
 * device (DvHostFfn.shared_used); a 24-row prompt step and 6 one-row steps
 * give the logits of the part that runs them on the host (a host FFN that
 * offers none), bit for bit, and the device ran shared picks. A model
 * without such a shared expert is skipped. */
static void moe_shared_exact(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    enum { PR = 24, ND = 6 };
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    const int L = c->n_layers, V = c->vocab_size;
    HostFfn h, h0;
    if (host_ffn_init(&h, c, &M->weights, mc, tp, 32, L) != 0 ||
        host_ffn_init(&h0, c, &M->weights, mc, tp, 32, L) != 0) {
        printf("  (the host cannot run this model's experts) part 26 skipped\n");
        return;
    }
    h0.ffn.shared_used = NULL;   /* the host-only reference: no shared expert offered */
    h.stream_rows = h0.stream_rows = 0;
    char err[256] = "";
    CuModel *s = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 64, 32, &h.ffn, err,
                                       sizeof(err));
    CuModel *s0 = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 64, 32, &h0.ffn, err,
                                        sizeof(err));
    /* Whether some layer's shared expert is Q8_0 throughout: then the part must take it. */
    int q8sh = 0;
    for (int l = 0; mc->n_shared_experts > 0 && M->weights.moe_shared_w1 &&
                    M->weights.shared_w1_type_per_layer && l < L; l++)
        q8sh |= M->weights.moe_shared_w1[l] &&
                M->weights.shared_w1_type_per_layer[l] == GGUF_TYPE_Q8_0 &&
                M->weights.shared_w3_type_per_layer[l] == GGUF_TYPE_Q8_0 &&
                M->weights.shared_w2_type_per_layer[l] == GGUF_TYPE_Q8_0;
    if (s && s0 && h.shared_used == 0) {
        TEST_ASSERT(!q8sh, "a host layer's Q8_0 shared expert runs on the GPU (the check at "
                    "create passed)");
        printf("  (no host layer's shared expert is Q8_0) part 26 skipped\n");
    } else if (s && s0) {
        float *la = (float *)malloc((size_t)PR * V * sizeof(float));
        float *lb = (float *)malloc((size_t)PR * V * sizeof(float));
        int pt[PR], pp[PR], psl[PR], first = la && lb ? -1 : -3;
        unsigned char pw[PR];
        for (int i = 0; i < PR; i++) {
            pt[i] = 1 + (37 * i) % 900; pp[i] = i; psl[i] = 0; pw[i] = 1;
        }
        if (first == -1 &&
            (fwd(s, pt, pp, psl, pw, PR, la) != 0 || fwd(s0, pt, pp, psl, pw, PR, lb) != 0))
            first = -4;
        else if (first == -1 && memcmp(la, lb, (size_t)PR * V * sizeof(float)) != 0)
            first = 0;
        for (int k = 0; first == -1 && k < ND; k++) {
            int t = argmax(lb, V), pos = PR + k, sl = 0;
            unsigned char w1 = 1;
            if (fwd(s, &t, &pos, &sl, &w1, 1, la) != 0 || fwd(s0, &t, &pos, &sl, &w1, 1, lb) != 0)
                first = -4;
            else if (memcmp(la, lb, (size_t)V * sizeof(float)) != 0)
                first = k + 1;
        }
        const unsigned long long picks = cu_model_sx_picks(s);
        printf("  shared experts of %d layers on the GPU: %llu shared picks there; first differing "
               "step %d (-1: none)\n", h.shared_used, picks, first);
        TEST_ASSERT(first == -1,
                    "the shared experts on the GPU give the host's logits, bit for bit");
        TEST_ASSERT(picks == (unsigned long long)h.shared_used * (PR + ND),
                    "every host layer's shared picks ran on the GPU, one a row");
        free(la);
        free(lb);
    } else {
        TEST_ASSERT(0, "the split parts for part 26 are made");
        printf("  %s\n", err);
    }
    cu_model_free(s);
    cu_model_free(s0);
    host_ffn_free(&h);
    host_ffn_free(&h0);
}

/* Part 21 (row 5-245): the MoE split's GPU expert cache with the host's
 * bits. A split part with every MoE layer on the host and a cache of half
 * of each layer's experts (DvHostFfn.cache_bytes) runs 8 one-row steps and
 * a 6-row step (two slots) of the same tokens as the part without a cache:
 * the logits have the uncached part's bits at every step though the slots
 * refill between steps, and some picks ran on the device. Then the check at
 * create refuses a cache whose kernels differ (DAVROS_CU_HC_PLANT=1 offsets
 * the device's down outputs by one ulp): no slots, cache_why names the
 * first differing output, and the part runs as without one. With prompt
 * steps streamed from 16 rows (row 5-257) the cached part's prompt step
 * takes its slots' experts from them, and keeps the uncached streamed
 * part's bits. */
/* One run of part 21: a split part with a cache of `share` of each layer's
 * experts (1: all) against the part without one, a PR-row prompt step of
 * slot 0 then 8 one-row steps, both parts streaming prompt steps from
 * `stream` rows (0: never); returns the first step whose logits differ
 * (-1: none; -5: none, but the part did not report its cache exact through
 * cache_exact; -6: the part did not stream as asked), the picks the device
 * ran in *dev, and the streamed experts taken from the slots in *gathered. */
static int hot_cache_run(CuDev *d, LoadedModel *M, ThreadPool *tp, double share, int stream,
                         unsigned long long *dev, size_t *used_out, unsigned long long *gathered) {
    enum { PR = 40, ND = 8 };
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    const int L = c->n_layers, V = c->vocab_size;
    HostFfn h, h0;
    if (host_ffn_init(&h, c, &M->weights, mc, tp, 64, L) != 0 ||
        host_ffn_init(&h0, c, &M->weights, mc, tp, 64, L) != 0)
        return -2;
    h.stream_rows = h0.stream_rows = stream;
    size_t used = 0;
    const char *why = NULL;
    int exact = 0;
    const size_t per = (size_t)mc->expert_hidden_dim * (size_t)c->dim / 256 * (2 * 144 + 210);
    const int slots = (int)(share * mc->num_experts + 0.5);
    h.ffn.cache_bytes = per * (size_t)(slots > 0 ? slots : 1) * (size_t)L + 64u * 1048576u;
    h.ffn.cache_used = &used;
    h.ffn.cache_why = &why;
    h.ffn.cache_exact = &exact;
    char err[256] = "";
    CuModel *s = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 64, 64, &h.ffn, err,
                                       sizeof(err));
    CuModel *s0 = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 64, 64, &h0.ffn, err,
                                        sizeof(err));
    float *la = (float *)malloc((size_t)PR * V * sizeof(float));
    float *lb = (float *)malloc((size_t)PR * V * sizeof(float));
    int first = -3;
    *used_out = used;
    if (s && s0 && la && lb && used > 0) {
        first = -1;
        const unsigned long long d0 = cu_model_hc_device_picks(s);
        int pt[PR], pp[PR], psl[PR];
        unsigned char pw[PR];
        for (int i = 0; i < PR; i++) {
            pt[i] = 1 + (53 * i) % 1000; pp[i] = i; psl[i] = 0; pw[i] = 1;
        }
        if (fwd(s, pt, pp, psl, pw, PR, la) != 0 || fwd(s0, pt, pp, psl, pw, PR, lb) != 0)
            first = -4;
        else if (memcmp(la, lb, (size_t)PR * V * sizeof(float)) != 0)
            first = 0;
        for (int k = 0; first == -1 && k < ND; k++) {
            int t = argmax(lb, V), pos = PR + k, sl = 0;
            unsigned char w1 = 1;
            if (fwd(s, &t, &pos, &sl, &w1, 1, la) != 0 || fwd(s0, &t, &pos, &sl, &w1, 1, lb) != 0)
                first = -4;
            else if (memcmp(la, lb, (size_t)V * sizeof(float)) != 0)
                first = k + 1;
        }
        *dev = cu_model_hc_device_picks(s) - d0;
        *gathered = cu_model_st_gathered(s);
        if (first == -1 && exact != 1) first = -5;
        if (stream > 0 && h.stream_rows != stream) first = -6;
    } else if (why) {
        printf("  (cache: %s)\n", why);
    }
    free(la); free(lb);
    cu_model_free(s);
    cu_model_free(s0);
    host_ffn_free(&h);
    host_ffn_free(&h0);
    return first;
}

/* Part 21 (row 5-245): the MoE split's GPU expert cache with the host's
 * bits. Split parts with every MoE layer on the host and a cache of half
 * of each layer's experts, then of all of them (DvHostFfn.cache_bytes),
 * run a 40-row prompt step and 8 one-row steps of the same tokens as the
 * part without a cache: the logits have its bits at every step though the
 * slots refill between steps, and picks ran on the device. Then the check
 * at create refuses a cache whose kernels differ (DAVROS_CU_HC_PLANT=1
 * moves one device output by one ulp): no slots, cache_why names the
 * first differing output. */
static void moe_hot_cache(CuDev *d, LoadedModel *M, ThreadPool *tp) {
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    const int L = c->n_layers;
    /* Experts of a type with no host-order kernels (Q8_0, MXFP4), or Gemma 4's beside its
     * dense branch (no partial host runs): the cache is refused by name, and the rest needs
     * a cache. The first layer's types (the Qwen3.5 loader sets only the per-layer ones). */
    const TransformerWeights *W = &M->weights;
    const int t13 = W->expert_w13_quant_per_layer ? W->expert_w13_quant_per_layer[0]
                                                  : W->expert_w13_quant_type;
    const int t2 = W->expert_w2_quant_per_layer ? W->expert_w2_quant_per_layer[0]
                                                : W->expert_w2_quant_type;
    const int g4 = W->g4 && W->g4->router_scale;
    if (g4 || t13 != GGUF_TYPE_Q4_K || (t2 != GGUF_TYPE_Q4_K && t2 != GGUF_TYPE_Q6_K)) {
        HostFfn h;
        if (host_ffn_init(&h, c, &M->weights, mc, tp, 8, L) != 0) return;
        h.stream_rows = 0;
        size_t used = 1;
        const char *why = NULL;
        h.ffn.cache_bytes = 256u * 1048576u;
        h.ffn.cache_used = &used;
        h.ffn.cache_why = &why;
        char err[256] = "";
        CuModel *s = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 64, 8, &h.ffn, err,
                                           sizeof(err));
        printf("  expert types %d/%d: part %s, cache %.1f MB, why: %s; part 21 skipped\n", t13,
               t2, s ? "made" : "not made", (double)used / 1e6, why ? why : "(none)");
        /* Gemma 4's reason: its expert types, its widths, or the dense branch beside them. */
        const int named = why && (strstr(why, "no host-order GPU kernels") ||
                                  (g4 && (strstr(why, "multiples of 256") ||
                                          strstr(why, "beside its dense FFN"))));
        TEST_ASSERT(s && used == 0 && named,
                    "experts without host-order kernels: the cache is refused by name");
        cu_model_free(s);
        host_ffn_free(&h);
        return;
    }
    /* Then (row 5-257) both parts stream prompt steps from 16 rows: the
     * cached part's 40-row prompt step takes its slots' experts from them,
     * and its logits keep the uncached streamed part's bits. */
    for (int k = 0; k < 3; k++) {
        const double share = k == 1 ? 1.0 : 0.5;
        const int stream = k == 2 ? 16 : 0;
        unsigned long long dev = 0, gathered = 0;
        size_t used = 0;
        const int first = hot_cache_run(d, M, tp, share, stream, &dev, &used, &gathered);
        printf("  expert cache of %.0f%% of each layer's experts (%.1f MB)%s: %s; %llu picks ran "
               "on the device, %llu streamed experts from its slots\n", share * 100,
               (double)used / 1e6, stream ? ", prompt steps streamed" : "",
               first == -1 ? "every step has the uncached part's bits"
               : first == -5 ? "the uncached part's bits, but cache_exact not set"
               : first == -6 ? "not streamed"
               : first >= 0 ? "a step differs" : "not run", dev, gathered);
        if (first >= 0) printf("  the first differing step: %d (0: the prompt step)\n", first);
        TEST_ASSERT(first == -1 && dev > 0, "the cache changes no bit of the split's logits, "
                    "and the part says so (cache_exact)");
        if (stream)
            TEST_ASSERT(first == -1 && gathered > 0, "a streamed prompt step takes the cache's "
                        "experts from its slots, with the uncached streamed step's bits");
    }
    HostFfn h;
    if (host_ffn_init(&h, c, &M->weights, mc, tp, 8, L) != 0) return;
    h.stream_rows = 0;
    size_t used = 1;
    const char *why = NULL;
    h.ffn.cache_bytes = 256u * 1048576u;
    h.ffn.cache_used = &used;
    h.ffn.cache_why = &why;
    char err[256] = "";
    setenv("DAVROS_CU_HC_PLANT", "1", 1);
    CuModel *s = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 64, 8, &h.ffn, err,
                                       sizeof(err));
    unsetenv("DAVROS_CU_HC_PLANT");
    printf("  planted mismatch: %s, cache %.1f MB, why: %s\n", s ? "part made" : "no part",
           (double)used / 1e6, why ? why : "(none)");
    TEST_ASSERT(s && used == 0 && why && strstr(why, "differ from the host's") &&
                strstr(why, "output "), "a cache whose bits differ is refused, the first "
                "differing output named");
    cu_model_free(s);
    host_ffn_free(&h);
    /* A cache asked for more than the device then holds (--moe-cache-mib
     * auto sizes it from the free memory beside a smaller part, and the
     * part with it takes more): a first part with a full cache measures
     * what it takes, then all the device's memory but that less three
     * quarters of the slots is taken here. The
     * layers whose slots fit keep them, and the part runs with that cache. */
    if (host_ffn_init(&h, c, &M->weights, mc, tp, 8, L) != 0) return;
    h.stream_rows = 0;
    used = 0;
    why = NULL;
    const size_t per = (size_t)mc->expert_hidden_dim * (size_t)c->dim / 256 * (2 * 144 + 210);
    h.ffn.cache_bytes = per * (size_t)mc->num_experts * (size_t)L + 64u * 1048576u;
    h.ffn.cache_used = &used;
    h.ffn.cache_why = &why;
    void *hog = NULL;
    /* No F16 copies in either part: they are made after the cache and
     * give way to it, which would hide the shortfall. */
    const char *cp_old = getenv("DAVROS_CU_F16_COPIES_MB");
    char cp_keep[32] = "";
    if (cp_old) snprintf(cp_keep, sizeof(cp_keep), "%s", cp_old);
    setenv("DAVROS_CU_F16_COPIES_MB", "0", 1);
    CuModel *s1 = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 64, 8, &h.ffn, err,
                                        sizeof(err));
    /* With the full cache's part alive, what is free beside it, plus its
     * slots, is what a second part with the cache sees: leave it a
     * quarter of the slots. */
    const size_t full = used, fr1 = s1 ? cu_dev_free(d) : 0;
    cu_model_free(s1);
    used = 0;
    why = NULL;
    const size_t fr = cu_dev_free(d), keep = fr > fr1 + full ? fr - fr1 - full + full / 4 : 0;
    if (fr1 && keep && fr > keep && cudaMalloc(&hog, fr - keep) != cudaSuccess) hog = NULL;
    s = cu_model_create_split(d, c, &M->weights, mc, 0, L, 2, 64, 8, &h.ffn, err, sizeof(err));
    if (cp_old) setenv("DAVROS_CU_F16_COPIES_MB", cp_keep, 1);
    else unsetenv("DAVROS_CU_F16_COPIES_MB");
    printf("  a cache of %.0f MB asked with %.0f MB free: %s, cache %.1f MB%s%s\n",
           (double)h.ffn.cache_bytes / 1e6, (double)cu_dev_free(d) / 1e6,
           s ? "part made" : "no part", (double)used / 1e6, why ? ", why: " : "", why ? why : "");
    TEST_ASSERT(hog && s && used > 0 && used < h.ffn.cache_bytes - 64u * 1048576u,
                "a cache asked for more than the device's room keeps the slots that fit");
    cu_model_free(s);
    cudaFree(hog);
    host_ffn_free(&h);
}

/* LoRA adapters and steering on a part (row 5-93), as test_vk_model's part 23. Two seeded
 * rank-8 adapters on all seven targets (f16 values, as a .lora.bin holds) and a seeded control
 * vector; slot 0 runs adapter a, slot 1 adapter b and steering, slot 2 nothing. One 3-row
 * decode step after each slot's own 8-row prompt step: each row's logits against the CPU's run
 * of the same sequence with the same extras (GEMM_MAX_REL: the prompt steps run on cuBLAS),
 * and the plain row bit for bit against the same steps on a part that never had extras. A
 * part whose steps do not apply them is caught by the CPU comparison, a row given another
 * row's adapter too. */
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
static void extras_cpu(LoadedModel *M, ThreadPool *tp, const int *seq, const DvRowExtras *ex,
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

/* The test adapters' scale for M, as test_vk_model's lora_scale_pick(). */
static void lora_scale_pick(LoadedModel *M, ThreadPool *tp, const int *seq, LoRAWeights *la,
                            LoRAWeights *lb) {
    const int V = M->config.vocab_size;
    float *ref = (float *)malloc((size_t)V * sizeof(float));
    float *base = (float *)malloc((size_t)V * sizeof(float));
    const DvRowExtras none = { NULL, { NULL, 0.0f, STEER_ADD, 0, -1 } };
    float s = 1.0f;
    if (ref && base) {
        extras_cpu(M, tp, seq, &none, base);
        for (; s < 4.0f; s *= 2.0f) {
            lora_scale_set(la, s);
            const DvRowExtras a = { la, { NULL, 0.0f, STEER_ADD, 0, -1 } };
            extras_cpu(M, tp, seq, &a, ref);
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
static int extras_gpu(CuModel *g, const int *seq, const DvRowExtras *ex, float *gl) {
    int ps[9], sl[9];
    unsigned char wt[9];
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < 8; i++) { ps[i] = i; sl[i] = s; wt[i] = 0; }
        DvRowExtras e8[8];
        for (int i = 0; ex && i < 8; i++) e8[i] = ex[s];
        if (cu_model_set_extras(g, ex ? e8 : NULL, 8) != 0 ||
            fwd(g, seq + 9 * s, ps, sl, wt, 8, NULL) != 0)
            return -1;
    }
    int tk[3];
    for (int s = 0; s < 3; s++) { tk[s] = seq[9 * s + 8]; ps[s] = 8; sl[s] = s; wt[s] = 1; }
    if (cu_model_set_extras(g, ex, 3) != 0) return -1;
    return fwd(g, tk, ps, sl, wt, 3, gl);
}

static void row_extras(CuDev *dv, LoadedModel *M, ThreadPool *tp, const int *seq24) {
    char err[256] = "";
    const int V = M->config.vocab_size;
    CuModel *g = cu_model_create(dv, &M->config, &M->weights, &M->moe_config, 0,
                                 M->config.n_layers, 3, 64, 24, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model (LoRA and steering)");
    if (!g) return;
    if (!cu_model_extras(g, NULL)) {
        const char *why[2];
        (void)cu_model_extras(g, why);
        printf("  (%s) LoRA and steering skipped\n", why[0]);
        cu_model_free(g);
        return;
    }
    cu_model_set_q8_activations(g, 0);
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
    /* Both runs are g's, the one without extras first: a third copy of the weights, beside
     * main()'s model and g, does not fit a 23 GiB card for Qwen3-4B Q8_0 (part 24's model). */
    const int ok = made && gl && gp && ref && base && extras_gpu(g, seq, NULL, gp) == 0 &&
                   extras_gpu(g, seq, ex, gl) == 0;
    TEST_ASSERT(ok, "gpu steps with and without adapters and steering");
    /* The prompt steps run on cuBLAS (F16 inputs), so the bound is theirs. */
    const double bound = GEMM_MAX_REL;
    for (int s = 0; ok && s < 3; s++) {
        extras_cpu(M, tp, seq + 9 * s, &ex[s], ref);
        const DvRowExtras none = { NULL, { NULL, 0.0f, STEER_ADD, 0, -1 } };
        extras_cpu(M, tp, seq + 9 * s, &none, base);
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
    const int okp = ok && extras_gpu(g, seq, ex, gl) == 0;
    if (okp) extras_cpu(M, tp, seq + 9, &ex[1], ref);
    const double ep = okp ? rel_l2(gl + (size_t)V, ref, V) : 1.0;
    printf("  slot 1 (adapter b, project): relative L2 %.2e vs the CPU\n", ep);
    TEST_ASSERT(okp && ep < bound && argmax(gl + (size_t)V, V) == argmax(ref, V),
                "steering's project mode matches the CPU's");
    free(gl); free(gp); free(ref); free(base);
    cu_model_free(g);
    lora_free(&la);
    lora_free(&lb);
    steer_vec_free(&sv);
}

/* cu_model_supported refuses every Config and weight feature the kernels do
 * not implement (2026-12-02: a Command-R file passed it). Needs no GPU and
 * no model file, only the host's helpers (cu_set_host): a small dense F16
 * model is taken, then each feature alone must be refused. A family that
 * adds a feature the kernels lack adds its case here and its refusal there. */
enum { SR_L = 2, SR_DIM = 256 };
static float sr_norm[SR_DIM], sr_bias[SR_DIM], sr_embd[8 * SR_DIM];
static float *sr_norms[SR_L], *sr_biases[SR_L], *sr_none[SR_L];
static tn_i8 *sr_ws[SR_L], *sr_none_w[SR_L];
static int sr_types[SR_L], sr_ffn_dim[SR_L];
static Gemma4Weights sr_g4;
static Gemma3nWeights sr_g3n;
static Qwen4Weights sr_q4;
static float sr_sparsity[SR_L];
static void supported_refusals(void) {
    static float sr_w[SR_DIM * SR_DIM];
    Config c0;
    TransformerWeights w0;
    MoEConfig mc;
    memset(&c0, 0, sizeof(c0)); memset(&w0, 0, sizeof(w0)); memset(&mc, 0, sizeof(mc));
    c0.dim = SR_DIM; c0.hidden_dim = SR_DIM; c0.n_layers = SR_L; c0.n_heads = 4; c0.n_kv_heads = 2;
    c0.vocab_size = 8; c0.seq_len = 64; c0.rope_theta = 10000.0f; c0.rms_norm_eps = 1e-5f;
    c0.rope_yarn_attn_factor = 1.0f;
    for (int l = 0; l < SR_L; l++) {
        sr_norms[l] = sr_norm; sr_biases[l] = sr_bias; sr_ws[l] = (tn_i8 *)(void *)sr_w;
        sr_types[l] = WEIGHT_TYPE_F16;
    }
    w0.wq = w0.wk = w0.wv = w0.wo = w0.w1 = w0.w2 = w0.w3 = sr_ws;
    w0.wq_type = w0.wk_type = w0.wv_type = w0.wo_type = sr_types;
    w0.w1_type = w0.w2_type = w0.w3_type = sr_types;
    w0.rms_att_weight = w0.rms_ffn_weight = sr_norms;
    w0.rms_post_att_weight = w0.rms_post_ffn_weight = w0.bo = w0.attn_sinks = sr_none;
    w0.rms_final_weight = sr_norm;
    w0.embd_f32 = sr_embd;
    const char *why = cu_model_supported(&c0, &w0, &mc);
    char msg[200];
    snprintf(msg, sizeof(msg), "cu_model_supported takes a small dense F16 model (%s)",
             why ? why : "taken");
    TEST_ASSERT(why == NULL, msg);
    /* Row 5-09 (2026-12-09): YaRN with its amplitude, sliding windows, partial and LongRoPE
     * (Phi-3), attention sinks and the output bias (GPT-OSS). */
    {
        Config c = c0;
        TransformerWeights w = w0;
        c.rope_yarn_ext_factor = 1.0f; c.rope_freq_scale = 0.25f; c.rope_yarn_attn_factor = 1.19f;
        c.swa_window = 4096; c.swa_pattern = 2; c.rope_dim = 8; c.rope_factors_long = sr_bias;
        w.bo = w.attn_sinks = sr_biases;
        why = cu_model_supported(&c, &w, &mc);
        snprintf(msg, sizeof(msg), "cu_model_supported takes YaRN, sliding windows, partial "
                 "RoPE, LongRoPE, sinks and an output bias (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        c.rope_dim = 7;
        TEST_ASSERT(cu_model_supported(&c, &w, &mc) != NULL,
                    "cu_model_supported refuses an odd partial-rotary width");
    }
    /* Row 5-13 (2026-12-10): GPT-OSS's routing (softmax of the picks, a router logit bias),
     * expert biases, clamped SwiGLU, MXFP4 experts and its file-kept Q8_0 embedding. */
    {
        Config c = c0;
        TransformerWeights w = w0;
        MoEConfig m = mc;
        static int mx_types[SR_L];
        for (int l = 0; l < SR_L; l++) mx_types[l] = GGUF_TYPE_MXFP4;
        m.is_moe = true; m.num_experts = 4; m.num_experts_per_tok = 2;
        m.expert_hidden_dim = SR_DIM; m.expert_gating_func = MOE_GATING_SOFTMAX_WEIGHT;
        w.has_expert_quant = 1; w.moe_gate_w = sr_ws; w.w3 = sr_none_w;
        w.expert_w13_quant_per_layer = w.expert_w2_quant_per_layer = mx_types;
        w.moe_gate_b = w.moe_b1 = w.moe_b2 = w.moe_b3 = sr_biases;
        c.act_type = 3;
        why = cu_model_supported(&c, &w, &m);
        snprintf(msg, sizeof(msg), "cu_model_supported takes GPT-OSS's routing, expert biases, "
                 "clamped SwiGLU and MXFP4 experts (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        /* DeepSeek-V3 (row 5-10, 2026-12-21): a selection bias, groups and a leading dense
         * layer run (the MoE split streams the bias with its host layers). */
        w.moe_probs_b = sr_biases;
        MoEConfig mv = m;
        Config cv = c;
        cv.act_type = 0;   /* SiLU: a leading dense layer's FFN (GPT-OSS's act has none) */
        mv.n_expert_groups = 2; mv.n_group_used = 1; mv.first_k_dense_replace = 1;
        mv.expert_gating_func = MOE_GATING_SIGMOID;
        TransformerWeights wv = w;
        wv.w3 = w0.w3;   /* the dense layer's up projection (GPT-OSS's block has none) */
        why = cu_model_supported(&cv, &wv, &mv);
        snprintf(msg, sizeof(msg), "cu_model_supported takes DeepSeek-V3's selection bias, groups "
                 "and a leading dense layer (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        TEST_ASSERT(cu_model_supported(&c, &w0, &mc) != NULL,
                    "cu_model_supported refuses the clamped SwiGLU in a dense model");
        Config cn = c0;   /* SmolLM3's NoPE layers (row 5-13, 2026-12-21) */
        cn.nope_step = 4;
        TEST_ASSERT(cu_model_supported(&cn, &w0, &mc) == NULL,
                    "cu_model_supported takes SmolLM3's NoPE layers");
        /* Granite (row 5-13, 2026-12-21): the residual and logit scales; Granite-MoE's
         * experts add their output unscaled, so a MoE model with the residual scale stays
         * refused. */
        Config cg = c0;
        cg.residual_scale = 0.22f; cg.logit_scale = 0.25f;
        TEST_ASSERT(cu_model_supported(&cg, &w0, &mc) == NULL,
                    "cu_model_supported takes Granite's residual and logit scales");
        Config cgm = c;
        cgm.residual_scale = 0.22f;
        w.moe_probs_b = NULL;   /* the residual scale alone refuses this GPT-OSS model */
        TEST_ASSERT(cu_model_supported(&cgm, &w, &m) != NULL,
                    "cu_model_supported refuses Granite-MoE's residual scale");
        Config cc2 = c0;   /* Gemma 2's attention soft-cap (row 5-13, 2026-12-21) */
        cc2.attn_softcap = 50.0f;
        TEST_ASSERT(cu_model_supported(&cc2, &w0, &mc) == NULL,
                    "cu_model_supported takes Gemma 2's attention soft-cap");
        /* A file-kept Q8_0 table with a Q8_0 head runs; with no head it can upload it does
         * not. */
        TransformerWeights we = w0;
        we.embd_f32 = NULL; we.embd_raw = sr_embd; we.embd_raw_type = GGUF_TYPE_Q8_0;
        TEST_ASSERT(cu_model_supported(&c0, &we, &mc) != NULL,
                    "cu_model_supported refuses a file-kept table with no head it can upload");
        we.wcls_raw = sr_embd; we.wcls_raw_type = GGUF_TYPE_Q8_0;
        why = cu_model_supported(&c0, &we, &mc);
        snprintf(msg, sizeof(msg), "cu_model_supported takes a file-kept Q8_0 embedding with a "
                 "Q8_0 head (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        /* A K-quant table (Qwen3.5-2B Q4_K_M's Q6_K token_embd) decodes rows of 256-element
         * blocks: a row is the model's width, not one 32-element block. */
        we.embd_raw_type = GGUF_TYPE_Q6_K;
        why = cu_model_supported(&c0, &we, &mc);
        snprintf(msg, sizeof(msg), "cu_model_supported takes a file-kept Q6_K embedding (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
    }
    /* Q5_0 and Q5_1 routed experts (row 5-239), read in their own blocks: each matrix's
     * width checked for its own type, so Q5_x down experts 96 wide run (26B-A4B's are 704 =
     * 22 x 32) where a Q4_K or Q6_K down of that width is refused. */
    {
        static int q5_0[SR_L] = { GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_0 };
        static int q5_1[SR_L] = { GGUF_TYPE_Q5_1, GGUF_TYPE_Q5_1 };
        static int q4k[SR_L] = { GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K };
        static int q6k[SR_L] = { GGUF_TYPE_Q6_K, GGUF_TYPE_Q6_K };
        static int q5k[SR_L] = { GGUF_TYPE_Q5_K, GGUF_TYPE_Q5_K };
        TransformerWeights w = w0;
        MoEConfig m = mc;
        m.is_moe = true; m.num_experts = 4; m.num_experts_per_tok = 2;
        m.expert_hidden_dim = 96; m.expert_gating_func = MOE_GATING_SOFTMAX;
        w.has_expert_quant = 1; w.moe_gate_w = sr_ws;
        w.expert_w13_quant_per_layer = q4k;
        const int *down[5] = { q5_0, q5_1, q4k, q6k, q5k };
        const char *dn[5] = { "Q5_0", "Q5_1", "Q4_K", "Q6_K", "Q5_K" };
        for (int i = 0; i < 5; i++) {
            w.expert_w2_quant_per_layer = (int *)down[i];
            why = cu_model_supported(&c0, &w, &m);
            snprintf(msg, sizeof(msg), "cu_model_supported %s Q4_K gate/up and %s down experts "
                     "96 wide (%s)", i < 2 ? "takes" : "refuses", dn[i], why ? why : "taken");
            TEST_ASSERT((why == NULL) == (i < 2), msg);
        }
        w.expert_w13_quant_per_layer = q5_1;
        w.expert_w2_quant_per_layer = q5_0;
        TEST_ASSERT(cu_model_supported(&c0, &w, &m) == NULL,
                    "cu_model_supported takes Q5_1 gate/up and Q5_0 down experts");
        /* Q5_K (Qwen3.6-35B-A3B UD's down projections, row 5-300) at 256 wide. */
        m.expert_hidden_dim = 256;
        w.expert_w13_quant_per_layer = w.expert_w2_quant_per_layer = q5k;
        why = cu_model_supported(&c0, &w, &m);
        snprintf(msg, sizeof(msg), "cu_model_supported takes Q5_K experts 256 wide (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
    }
    /* Gemma 3 (2026-12-10): GeGLU, the embedding and query scales, both post-norms and the
     * sliding layers' own RoPE base. GeGLU in routed experts stays refused. */
    {
        Config c = c0;
        TransformerWeights w = w0;
        c.act_type = 2; c.embd_scale = 16.0f; c.attn_scale = 0.0625f;
        c.swa_window = 512; c.swa_pattern = 6;
        w.rms_post_att_weight = w.rms_post_ffn_weight = sr_norms;
        w.rope_freq_swa = sr_bias;
        why = cu_model_supported(&c, &w, &mc);
        snprintf(msg, sizeof(msg), "cu_model_supported takes Gemma 3's GeGLU, scales, post-norms "
                 "and sliding RoPE base (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        MoEConfig m = mc;
        m.is_moe = true; m.num_experts = 4; m.num_experts_per_tok = 2;
        TEST_ASSERT(cu_model_supported(&c, &w0, &m) != NULL,
                    "cu_model_supported refuses GeGLU in routed experts");
    }
    /* Row 5-232 (2026-12-13): a shared expert beside the routed ones, with Qwen2-MoE's
     * sigmoid gate or without one; a type the module does not read, a width past the FFN
     * buffers stay refused, and a split's host layers leave theirs to the host. */
    {
        static tn_i8 *sh_w[SR_L];
        static int sh_t[SR_L], ex_t[SR_L], sh_bad[SR_L] = { GGUF_TYPE_TQ1_0, GGUF_TYPE_TQ1_0 };
        for (int l = 0; l < SR_L; l++) {
            sh_w[l] = sr_ws[l]; sh_t[l] = GGUF_TYPE_Q8_0; ex_t[l] = GGUF_TYPE_Q8_0;
        }
        TransformerWeights w = w0;
        MoEConfig m = mc;
        m.is_moe = true; m.num_experts = 4; m.num_experts_per_tok = 2;
        m.expert_hidden_dim = SR_DIM; m.expert_gating_func = MOE_GATING_SOFTMAX;
        m.n_shared_experts = 1; m.shared_expert_hidden_dim = SR_DIM;
        w.has_expert_quant = 1; w.moe_gate_w = sr_ws; w.w3 = sr_none_w;
        w.expert_w13_quant_per_layer = w.expert_w2_quant_per_layer = ex_t;
        w.moe_shared_w1 = w.moe_shared_w3 = w.moe_shared_w2 = sh_w;
        w.shared_w1_type_per_layer = w.shared_w3_type_per_layer = sh_t;
        w.shared_w2_type_per_layer = sh_t;
        why = cu_model_supported(&c0, &w, &m);
        snprintf(msg, sizeof(msg), "cu_model_supported takes a shared expert (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        w.moe_shared_gate = sr_biases;
        why = cu_model_supported(&c0, &w, &m);
        snprintf(msg, sizeof(msg), "cu_model_supported takes a gated shared expert (Qwen2-MoE) "
                 "(%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        TransformerWeights wb = w;
        wb.shared_w2_type_per_layer = sh_bad;
        TEST_ASSERT(cu_model_supported(&c0, &wb, &m) != NULL,
                    "cu_model_supported refuses a shared expert type the module does not read");
        static const unsigned char host[SR_L] = { 1, 1 };
        TEST_ASSERT(cu_model_supported_split(&c0, &wb, &m, host) == NULL,
                    "cu_model_supported leaves a host layer's shared expert to the host");
        MoEConfig mw = m;
        mw.shared_expert_hidden_dim = 2 * SR_DIM;   /* past hidden_dim (hb, hb2) */
        TEST_ASSERT(cu_model_supported(&c0, &w, &mw) != NULL,
                    "cu_model_supported refuses a shared expert wider than the FFN buffers");
    }
    /* Gemma 4 31B (row 5-221): a final soft-cap, the V norm, the sliding layers' own head
     * width and the global layers' own KV head count, V from K (no attn_v) and
     * layer_output_scale; 26B-A4B's experts beside the dense FFN (row 5-243 stage 2) and
     * E2B's and E4B's per-layer embeddings, shared KV and FFN widths (stage 3). */
    {
        Config c = c0;
        TransformerWeights w = w0;
        MoEConfig m = mc;
        static tn_i8 *g4_wv[SR_L];
        static const float *g4_scale[SR_L];
        static const float half = 0.5f;
        static Gemma4Weights g4;
        g4_wv[0] = sr_ws[0];   /* layer 0 sliding with attn_v, layer 1 global without */
        g4_scale[0] = g4_scale[1] = &half;
        g4.out_scale = g4_scale;
        c.act_type = 2; c.embd_scale = 16.0f; c.attn_scale = 1.0f; c.v_norm = 1;
        c.final_softcap = 30.0f; c.swa_window = 16; c.swa_pattern = 2; c.kv_heads_global = 1;
        m.has_qk_norm = true; m.attn_head_dim = 512; m.attn_head_dim_swa = 256;
        w.wv = g4_wv; w.g4 = &g4;
        w.rms_post_att_weight = w.rms_post_ffn_weight = sr_norms;
        w.qwen3moe_attn_q_norm = w.qwen3moe_attn_k_norm = sr_norms;
        why = cu_model_supported(&c, &w, &m);
        snprintf(msg, sizeof(msg), "cu_model_supported takes Gemma 4 31B's soft-cap, V norm, "
                 "per-layer widths and KV heads, V from K and output scale (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        MoEConfig mw = m;
        mw.attn_head_dim = 1024;
        TEST_ASSERT(cu_model_supported(&c, &w, &mw) != NULL,
                    "cu_model_supported refuses a head width above 512");
        Config cn = c;
        cn.v_norm = 0;
        TEST_ASSERT(cu_model_supported(&cn, &w, &mc) != NULL,
                    "cu_model_supported refuses a layer without attn_v outside wide heads");
        /* 26B-A4B (row 5-243): routed GELU experts beside the dense GeGLU branch, a
         * post-FFN norm after both, on the device and beside the MoE split. */
        static Gemma4Weights g4m;
        static const float *g4_rs[SR_L];
        static int q8e[SR_L] = { GGUF_TYPE_Q8_0, GGUF_TYPE_Q8_0 };
        static const unsigned char g4host[SR_L] = { 1, 0 };
        g4m = g4;
        g4_rs[0] = g4_rs[1] = sr_norm;
        g4m.router_scale = g4m.expert_scale = g4_rs;
        g4m.pre_norm_2 = g4m.post_norm_1 = g4m.post_norm_2 = sr_norms;
        TransformerWeights wm = w;
        wm.has_expert_quant = 1; wm.moe_gate_w = sr_ws; wm.g4 = &g4m;
        wm.expert_w13_quant_per_layer = wm.expert_w2_quant_per_layer = q8e;
        MoEConfig mm = m;
        mm.is_moe = true; mm.num_experts = 4; mm.num_experts_per_tok = 2;
        mm.expert_hidden_dim = SR_DIM; mm.expert_gating_func = MOE_GATING_SOFTMAX;
        mm.expert_weights_norm = 1;
        why = cu_model_supported(&c, &wm, &mm);
        snprintf(msg, sizeof(msg), "cu_model_supported takes Gemma 4 26B-A4B's experts beside the "
                 "dense FFN (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        TEST_ASSERT(cu_model_supported_split(&c, &wm, &mm, g4host) == NULL,
                    "cu_model_supported takes Gemma 4 26B-A4B beside the MoE split");
        /* E2B and E4B (stage 3): layer 1 reads layer 0's KV, its FFN is twice as wide, and
         * every layer takes a per-layer embedding (its table decoded on the host). */
        static Gemma4Weights g4e;
        static tn_i8 *g4e_w[SR_L];
        static int g4e_t[SR_L], g4e_ffn[SR_L] = { 2 * SR_DIM, 4 * SR_DIM };
        static float *g4e_n[SR_L];
        static uint16_t g4e_tok[8 * SR_L * 32];
        g4e = g4;
        for (int l = 0; l < SR_L; l++) {
            g4e_w[l] = sr_ws[l]; g4e_t[l] = WEIGHT_TYPE_F16; g4e_n[l] = sr_norm;
        }
        g4e.tok = g4e_tok; g4e.tok_type = GGUF_TYPE_F16;
        g4e.model_proj[0] = sr_ws[0]; g4e.model_proj_type[0] = WEIGHT_TYPE_F16;
        g4e.proj_norm = sr_norm;
        g4e.gate = g4e.proj = g4e_w; g4e.gate_type = g4e.proj_type = g4e_t;
        g4e.post_norm = g4e_n;
        Config ce = c;
        ce.kv_layers = 1; ce.ple_dim = 32; ce.hidden_dim = 4 * SR_DIM;
        TransformerWeights we = w;
        we.g4 = &g4e; we.ffn_dim = g4e_ffn;
        why = cu_model_supported(&ce, &we, &m);
        snprintf(msg, sizeof(msg), "cu_model_supported takes E2B's shared KV, per-layer FFN "
                 "widths and per-layer embeddings (%s)", why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        Config cp = ce;
        cp.ple_dim = 24;
        TEST_ASSERT(cu_model_supported(&cp, &we, &m) != NULL,
                    "cu_model_supported refuses a per-layer embedding width not a multiple of 32");
        TransformerWeights wf = we;
        static int g4e_odd[SR_L] = { 2 * SR_DIM, 4 * SR_DIM - 16 };
        wf.ffn_dim = g4e_odd;
        TEST_ASSERT(cu_model_supported(&ce, &wf, &m) != NULL,
                    "cu_model_supported refuses a layer's FFN width not a multiple of 32");
    }
    static const char *const what[] = {
        "LayerNorm (Phi-2)", "a parallel attention + FFN block", "an FFN up bias",
        "an FFN down bias", "an attention-norm bias", "a final-norm bias", "a classifier bias",
        "a gateless FFN (no w3)", "NoPE layers' temperature (Llama 4)",
        "an FFN-norm bias (StarCoder2)",
        "-", "-",   /* Granite's residual and logit scales (row 5-13): taken above */
        "a QK-norm over all heads (OLMo 2)",
        "-",   /* a shared expert's gate (Qwen2-MoE): row 5-232, taken below */
        "-",   /* layers reading an earlier layer's KV (Gemma 4 E2B/E4B): taken above */
        "a V norm without the QK-norm",
        "per-layer embeddings without their table",
        "Gemma 4's routed-expert tables on a dense model",
        "-",   /* per-layer FFN widths (Gemma 4 E2B): taken above */
        "a head width the attention does not take (8)",
        "an RWKV-6/RWKV-7 recurrent state",
        "Nemotron-H's Mamba-2 and latent MoE (the hybrid stack without LFM2's layers)",
        "a global layers' KV head count that leaves a query group past 8",
        "a layer without attn_v outside the wide-head attention",
        "AltUp streams (Gemma 3n)", "AltUp and LAuReL weights (Gemma 3n)",
        "the FFN's activation sparsity (Gemma 3n)",
        "sliding layers' own RoPE base with a partial rotary width",
        "-",   /* Gemma 2's attention soft-cap (row 5-13): taken above, granite_nope_softcap */
        "hyper-connections without Gated DeltaNet or routed experts",
    };
    for (size_t i = 0; i < sizeof(what) / sizeof(what[0]); i++) {
        if (what[i][0] == '-') continue;   /* runs on the device now */
        Config c = c0;
        TransformerWeights w = w0;
        MoEConfig m = mc;
        switch (i) {
        case 0: c.layer_norm = 1; break;
        case 1: c.parallel_ffn = 1; break;
        case 2: w.b1 = sr_biases; break;
        case 3: w.b2 = sr_biases; break;
        case 4: w.att_norm_b = sr_biases; break;
        case 5: w.final_norm_b = sr_bias; break;
        case 6: w.wcls_b = sr_bias; break;
        case 7: w.w3 = sr_none_w; break;
        case 8: c.nope_step = 4; c.attn_temp_floor = 8192; break;
        case 9: w.ffn_norm_b = sr_biases; break;
        case 10: c.residual_scale = 0.22f; break;
        case 11: c.logit_scale = 0.25f; break;
        case 12: c.qk_norm_full = 1; break;
        case 14: c.kv_layers = 1; break;
        case 15: c.v_norm = 1; break;
        case 16: c.ple_dim = 8; break;
        case 17: w.g4 = &sr_g4; sr_g4.router_scale = (const float **)sr_none; break;
        case 18: w.ffn_dim = sr_ffn_dim; break;
        case 19: m.has_qk_norm = true; m.attn_head_dim = 64; m.attn_head_dim_swa = 8;
                 c.swa_window = 16; c.swa_pattern = 2; break;
        case 20: m.is_rwkv7 = 1; break;
        case 21: m.is_nemotron_h = 1; break;
        case 22: c.n_kv_heads = 4; c.n_heads = 16; c.kv_heads_global = 1;
                 c.swa_window = 16; c.swa_pattern = 2; m.has_qk_norm = true;
                 m.attn_head_dim = 64; break;
        case 23: w.wv = sr_none_w; break;
        case 24: c.altup_n = 4; break;
        case 25: w.g3n = &sr_g3n; break;
        case 26: w.ffn_sparsity = sr_sparsity; break;
        case 27: w.rope_freq_swa = sr_bias; c.rope_dim = 8; break;
        case 28: c.attn_softcap = 50.0f; break;
        case 29: w.q4 = &sr_q4; break;
        default: break;
        }
        why = cu_model_supported(&c, &w, &m);
        snprintf(msg, sizeof(msg), "cu_model_supported refuses %s (%s)", what[i],
                 why ? why : "accepted");
        TEST_ASSERT(why != NULL, msg);
    }
    /* LFM2 (row 5-271): the short convolutions run, but only from the hybrid stack's layers
     * (an LFM2 MoEConfig without them is refused). */
    {
        MoEConfig ml = mc;
        ml.is_nemotron_h = 1;
        ml.sconv_layers = 1;
        TEST_ASSERT(cu_model_supported(&c0, &w0, &ml) != NULL,
                    "cu_model_supported refuses LFM2's mask without the hybrid stack's layers");
    }
    /* A MoE layer has no dense FFN (w3 NULL: its experts are moe_w*): as
     * the split's host layers, not a gateless FFN. */
    {
        TransformerWeights w = w0;
        MoEConfig m = mc;
        static unsigned char host[SR_L];
        memset(host, 1, sizeof(host));
        w.w3 = sr_none_w;
        m.is_moe = true; m.num_experts = 4; m.num_experts_per_tok = 2;
        why = cu_model_supported_split(&c0, &w, &m, host);
        snprintf(msg, sizeof(msg), "a MoE model's host layers (no dense w3) are taken (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
    }
    /* Qwen3.5's Gated DeltaNet (row 5-231's CUDA commit): a 128-wide state runs; other state
     * widths and tensor parallel do not. */
    {
        static float *q35_f[SR_L];
        static int *q35_t[5] = { sr_types, sr_types, sr_types, sr_types, sr_types };
        MoEConfig q = mc;
        q.has_linear_attn = 1; q.full_attention_interval = 2; q.attn_head_dim = 64;
        q.attn_rope_dim = 16; q.ssm_conv_kernel = 4; q.ssm_group_count = 2;
        q.ssm_time_step_rank = 2; q.ssm_state_size = 128; q.ssm_inner_size = 256;
        TransformerWeights w = w0;
        for (int l = 0; l < SR_L; l++) q35_f[l] = sr_norm;
        memcpy(w.q35_ssm_type, q35_t, sizeof(q35_t));
        w.q35_ssm_conv1d = w.q35_ssm_a = w.q35_ssm_dt_bias = w.q35_ssm_norm = q35_f;
        why = cu_model_supported(&c0, &w, &q);
        snprintf(msg, sizeof(msg), "cu_model_supported takes Qwen3.5's Gated DeltaNet (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        /* llama.cpp's quantize keeps alpha and beta in F32 (Qwen3.6-35B-A3B UD, bartowski's
         * Qwen3.5): they run on the F32 GEMV; an F32 qkv does not. */
        static int f32_t[SR_L] = { WEIGHT_TYPE_F32, WEIGHT_TYPE_F32 };
        static int *q35_ab[5] = { sr_types, sr_types, f32_t, f32_t, sr_types };
        memcpy(w.q35_ssm_type, q35_ab, sizeof(q35_ab));
        why = cu_model_supported(&c0, &w, &q);
        snprintf(msg, sizeof(msg),
                 "cu_model_supported takes F32 Gated DeltaNet alpha and beta (%s)",
                 why ? why : "taken");
        TEST_ASSERT(why == NULL, msg);
        w.q35_ssm_type[0] = f32_t;
        TEST_ASSERT(cu_model_supported(&c0, &w, &q) != NULL,
                    "cu_model_supported refuses an F32 Gated DeltaNet qkv");
        memcpy(w.q35_ssm_type, q35_t, sizeof(q35_t));
        TEST_ASSERT(cu_tp_supported(&c0, &w, &q, 2) != NULL,
                    "cu_tp_supported refuses to split a Gated DeltaNet model");
        MoEConfig q2 = q;
        q2.ssm_state_size = 64; q2.ssm_inner_size = 128;
        TEST_ASSERT(cu_model_supported(&c0, &w, &q2) != NULL,
                    "cu_model_supported refuses a Gated DeltaNet state other than 128 wide");
        q2 = q;
        q2.is_moe = true;
        TEST_ASSERT(cu_model_supported(&c0, &w, &q2) != NULL,
                    "cu_model_supported refuses Qwen3.5-MoE's routed experts");
    }
}

/* Runs the model checks on the model the variable env names too (DAVROS_TEST_MLA_MODEL: a
 * DeepSeek-V3-layout GGUF such as tools/mktiny_mla.py writes; DAVROS_TEST_LFM2_MODEL: an LFM2
 * one from tools/mktiny_lfm2.py), in a child process (test_vk_model's model_fork): the CPU
 * reference weights are built once a process, for one model. Returns 1 in the child, which
 * carries on with DAVROS_TEST_MODEL set to that model and neither variable set; 0 in the
 * parent once the child has exited, whose status is one check. Call it before the device is
 * opened. */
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

/* Row 5-280 (no device needed): dv_nt_copy, the streamed steps' staging
 * fill, leaves the source's bytes at every destination alignment (its
 * plain head and tail around the streaming-store lines), at sizes under
 * DV_NT_COPY_MIN (memcpy), at it, and past it with a tail, and writes
 * nothing past n, in each form this CPU has (AVX-512, AVX2, memcpy). */
static void nt_copy_bytes(void) {
    enum { CAP = (1 << 18) + 256 };
    unsigned char *src = (unsigned char *)malloc(CAP), *dst = (unsigned char *)malloc(CAP + 64);
    int ok = src && dst;
    for (size_t k = 0; ok && k < CAP; k++) src[k] = (unsigned char)(k * 131u + (k >> 9));
    const size_t sizes[] = { 0, 1, 63, 4096, DV_NT_COPY_MIN - 1, DV_NT_COPY_MIN,
                             DV_NT_COPY_MIN + 1, DV_NT_COPY_MIN + 63, (size_t)1 << 18 };
    for (int lv = dv_nt_level(); lv >= 0; lv--)
        for (size_t z = 0; ok && z < sizeof(sizes) / sizeof(sizes[0]); z++)
            for (int a = 0; ok && a < 64; a += a < 8 ? 1 : 7) {
                const size_t n = sizes[z];
                memset(dst, 0xA5, CAP + 64);
                dv_nt_copy_at(lv, dst + a, src + (a * 3) % 64, n);
                dv_nt_fence();
                ok = memcmp(dst + a, src + (a * 3) % 64, n) == 0 && dst[a + n] == 0xA5 &&
                     (a == 0 || dst[a - 1] == 0xA5);
            }
    printf("  the staging fill's copy here: %s\n", dv_nt_kind());
    TEST_ASSERT(ok, "the staging fill's streaming-store copy: memcpy's bytes, nothing past n");
    free(src);
    free(dst);
}

#endif

int main(void) {
#if !defined(DAVROS_HAS_CUDA)
    printf("  (built without CUDA: make CUDA=1) skipped\n");
    TEST_SUMMARY();
#else
    setvbuf(stdout, NULL, _IONBF, 0);   /* a run killed by a timeout keeps what it printed */
    tn_simd_init();
    tn_q8_0_f32_activations = 1;
    cu_set_host(dv_backend_host());
    supported_refusals();
    /* Row 5-269 (no device needed): the fixed stream count is the shared
     * rule's, capped at 256 rows: Qwen3-30B-A3B's shape (128 experts, top
     * 8) keeps 256, GPT-OSS-20B's (32, top 4, MXFP4) 64, and Qwen4-35B-A3B's
     * (256, top 8), 512 by the shared rule, gets 256; an integrated GPU 0. */
    TEST_ASSERT(cu_stream_rows_fixed(128, 8, 0, 0) == 256 &&
                    cu_stream_rows_fixed(32, 4, 1, 0) == 64 &&
                    cu_stream_rows_fixed(256, 8, 0, 0) == 256 &&
                    cu_stream_rows_fixed(256, 8, 0, 1) == 0,
                "the MoE split's fixed stream rows: the shared rule's, at most 256");
    /* Row 5-278: PCIe 5.0 x16 (32 GT/s a lane) streams from 128 rows; 4.0
     * x16, 5.0 x8 and an unknown link keep the fixed count, and a count
     * already under 128 stays. */
    TEST_ASSERT(cu_stream_rows_link(256, 32, 16) == 128 &&
                    cu_stream_rows_link(256, 16, 16) == 256 &&
                    cu_stream_rows_link(256, 32, 8) == 256 &&
                    cu_stream_rows_link(256, 0, 0) == 256 &&
                    cu_stream_rows_link(64, 32, 16) == 64 && cu_stream_rows_link(0, 32, 16) == 0,
                "the MoE split's stream rows by host link: 128 on PCIe 5.0 x16");
    nt_copy_bytes();
    if (!model_fork("DAVROS_TEST_MLA_MODEL", "MLA", "tools/mktiny_mla.py", &g_mla_child))
        (void)model_fork("DAVROS_TEST_LFM2_MODEL", "LFM2", "tools/mktiny_lfm2.py", &g_lfm2_child);
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    char err[256] = "";
    const char *dv = getenv("DAVROS_CU_DEVICE");
    CuDev *d = cu_dev_open(dv ? atoi(dv) : -1, err, sizeof(err));
    cu_set_host(dv_backend_host());
    ThreadPool *tp = threadpool_create(4);
    static LoadedModel M;
    /* A MoE model takes part 14 alone, whose count needs no device. */
    if (!d) {
        weights_gguf_set_r16_defer(1);   /* GGUF rows, as below */
        int moe = load_gguf_model(&M, path, true, 0, tp, false) == TN_OK && M.moe_config.is_moe;
        weights_gguf_set_r16_defer(0);
        if (moe) moe_split(NULL, &M, tp);
        printf("  (no " CU_API " device: %s) skipped\n", err);
        if (M.state) loaded_model_free(&M);
        threadpool_destroy(tp);
        TEST_SUMMARY();
    }
    printf("  device: %s, model %s\n", cu_dev_name(d), path);
    /* GGUF rows for the device's upload, as a --device server loads them: the
     * Q8_0 16-row and Q4_K expert x8 forms are the CPU's (weights_gguf_r16_realize). */
    weights_gguf_set_r16_defer(1);
    int loaded = load_gguf_model(&M, path, true, 0, tp, false) == TN_OK;
    weights_gguf_set_r16_defer(0);
    TEST_ASSERT(loaded, "load model");
    if (!loaded) { threadpool_destroy(tp); cu_dev_close(d); TEST_SUMMARY(); }
    if (g_mla_child || g_lfm2_child) {
        const char *mw = cu_model_supported(&M.config, &M.weights, &M.moe_config);
        TEST_ASSERT(g_mla_child ? M.moe_config.has_mla && !mw : M.moe_config.sconv_layers && !mw,
                    g_mla_child ? "the MLA model runs on " CU_API
                                : "the LFM2 model runs on " CU_API);
        if (mw) printf("  %s\n", mw);
    }
    if (M.weights.q4 && M.moe_config.qsa_ratio > 0) g_qsa_grains = 2;
    if (M.moe_config.is_moe) {
        (void)cpu_weights(&M);   /* before the upload: it changes a K-quant head */
        moe_split(d, &M, tp);
        moe_device(d, &M, tp);
        /* Part 9b on the experts (row 5-181), where they run on the device. */
        if (!cu_model_supported(&M.config, &M.weights, &M.moe_config)) {
            mixed_invariance(d, &M);
            gemm_max_rows(d, &M);
        }
        /* Parts 21, 22 and 23 on a recurrent MoE model (Qwen4). */
        if (!cu_model_supported(&M.config, &M.weights, &M.moe_config)) {
            recurrent_slots(d, &M, tp);
            qsa_sparse(d, &M, tp);
            draft_undo(d, &M);
            odd_rows(d, &M);
            taps_check(d, &M, tp);
        }
        loaded_model_free(&M); threadpool_destroy(tp); cu_dev_close(d);
        TEST_SUMMARY();
    }
    /* matrix.sh counts "(no model ...) skipped" as a host without its
     * models, so this line is not worded that way. */
    printf("  (not a MoE model) parts 14, 18, 20, 21 and 26 skipped: the MoE split, the experts on "
           CU_API ", the GPU expert cache\n");
    const char *why = cu_model_supported(&M.config, &M.weights, &M.moe_config);
    if (!why) (void)cpu_weights(&M);   /* before the upload: it changes a K-quant head */
    if (why) {
        printf("  (model not supported on " CU_API ": %s) skipped\n", why);
        loaded_model_free(&M); threadpool_destroy(tp); cu_dev_close(d);
        TEST_SUMMARY();
    }
    int V = M.config.vocab_size;
    CuModel *gm = cu_model_create(d, &M.config, &M.weights, &M.moe_config, 0, M.config.n_layers, 2, 320, 32,
                                  err, sizeof(err));
    TEST_ASSERT(gm != NULL, "upload the model");
    if (!gm) {
        printf("  %s\n", err);
        loaded_model_free(&M); threadpool_destroy(tp); cu_dev_close(d);
        TEST_SUMMARY();
    }
    printf("  device memory: %.1f MB\n", (double)cu_model_device_bytes(gm) / 1e6);
    if (room_for_copy(gm, "part bytes")) fixed_bytes(d, &M);
    cu_model_set_q8_activations(gm, 0);
    int toks[8];
    const int tok_ok = prompt_tokens(&M, toks) == 0;
    TEST_ASSERT(tok_ok, "the model's tokenizer gives the 8 prompt tokens");
    if (!tok_ok) {
        cu_model_free(gm); loaded_model_free(&M); threadpool_destroy(tp); cu_dev_close(d);
        TEST_SUMMARY();
    }
    printf("  prompt tokens: %d %d %d %d %d %d %d %d\n", toks[0], toks[1], toks[2], toks[3],
           toks[4], toks[5], toks[6], toks[7]);
    {
        int seq24[24];
        for (int i = 0; i < 24; i++) seq24[i] = toks[i % 8];
        row_extras(d, &M, tp, seq24);
        /* DAVROS_CU_TEST_PART=extras (or dflash, swa, or tplong): that case alone. */
        const char *only = getenv("DAVROS_CU_TEST_PART");
        if (only && strcmp(only, "dflash") == 0) dflash_draft(d, &M, tp);
        if (only && strcmp(only, "swa") == 0) paged_swa(d, &M);
        if (only && strcmp(only, "paged") == 0) paged_kv(d, &M);
        if (only && strcmp(only, "tplong") == 0) tp_long_context(d, &M, gm);
        if (only && (strcmp(only, "extras") == 0 || strcmp(only, "dflash") == 0 ||
                     strcmp(only, "swa") == 0 || strcmp(only, "paged") == 0 ||
                     strcmp(only, "tplong") == 0)) {
            cu_model_free(gm); loaded_model_free(&M); threadpool_destroy(tp); cu_dev_close(d);
            TEST_SUMMARY();
        }
    }
    float *gl = (float *)malloc((size_t)24 * V * sizeof(float));
    single_rows(gm, &M, tp, toks, gl);
    /* 2. Slot 1 prefills the 8 tokens in one step (cuBLAS). */
    int pos8[8], slot8[8];
    unsigned char want8[8];
    for (int i = 0; i < 8; i++) { pos8[i] = i; slot8[i] = 1; want8[i] = i == 7; }
    TEST_ASSERT(fwd(gm, toks, pos8, slot8, want8, 8, gl) == 0, "gpu prefill step");
    /* The tensor-core prompt attention runs where the loaded code has it
     * (Turing or newer; not Volta, nor PTX for compute 7.0 alone). */
    int cur = 0, optin = 0;
    cudaGetDevice(&cur);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, cur);
    const MoEConfig *mc0 = &M.moe_config;
    int hd = (mc0->has_qk_norm || mc0->has_linear_attn) && mc0->attn_head_dim > 0
                 ? mc0->attn_head_dim : M.config.dim / M.config.n_heads;
    if (cu_attn_rows_ok(hd, cu_attn_rows_setup(optin)))
        TEST_ASSERT(cu_model_run_blocks(gm) > 0, "the 8-row prefill ran the tensor-core prompt attention");
    else
        TEST_ASSERT(cu_model_run_blocks(gm) == 0, "no tensor-core prompt attention: the prefill ran without it");
    double eb = rel_l2(gl, M.state->logits, V);
    printf("  8-row prefill (cuBLAS): relative L2 %.2e vs the CPU\n", eb);
    TEST_ASSERT(eb < GEMM_MAX_REL && argmax(gl, V) == argmax(M.state->logits, V), "8-row prefill matches the CPU");
    f16_saturates();
    float *ref7 = (float *)malloc((size_t)V * sizeof(float));
    memcpy(ref7, M.state->logits, (size_t)V * sizeof(float));
    if (room_for_copy(gm, "16 KiB shared memory")) small_smem(&M, toks, ref7);
    free(ref7);
    int seq[24];
    if (greedy(gm, &M, tp, toks, seq, gl)) {
        long_steps(gm, &M, tp, seq, gl);
        if (room_for_copy(gm, "two parts")) two_parts(d, &M, gm, seq);
        const int t0 = M.weights.wq_type[0];
        if (t0 != WEIGHT_TYPE_Q8_0 && t0 != WEIGHT_TYPE_Q8_0_R16 && dv_q8_0_source_type(t0) < 0 &&
            t0 != WEIGHT_TYPE_Q4K && t0 != WEIGHT_TYPE_Q4K_X8 && t0 != WEIGHT_TYPE_Q6K)
            printf("  (projections not on 8-bit activations) 8-bit activations skipped\n");
        else if (room_for_copy(gm, "8-bit activations"))
            q8_activations(d, &M, tp, seq);
        if (room_for_copy(gm, "batch invariance")) batch_invariance(d, &M);
        if (room_for_copy(gm, "paged KV")) paged_kv(d, &M);
        if (room_for_copy(gm, "sliding blocks")) paged_swa(d, &M);
        if (room_for_copy(gm, "integer GEMV invariance")) kq8_invariance(d, &M);
        if (room_for_copy(gm, "mixed steps")) mixed_invariance(d, &M);
        if (room_for_copy(gm, "max_rows and picks")) gemm_max_rows(d, &M);
        if (room_for_copy(gm, "greedy ids")) greedy_ids(d, &M);
        if (room_for_copy(gm, "K-quant batch invariance")) kq_invariance(d, &M);
        if (room_for_copy(gm, "copies and none")) copies_invariance(d, &M);
        if (room_for_copy(gm, "prompt chunks")) prompt_chunks(d, &M);
        if (room_for_copy(gm, "sliding window and sinks")) window_sinks(d, &M, tp, toks);
        if (room_for_copy(gm, "Granite, NoPE, soft-cap")) granite_nope_softcap(d, &M, tp, toks);
        if (room_for_copy(gm, "KV export")) kv_io_check(d, &M, tp, toks);
        if (room_for_copy(gm, "recurrent slots")) recurrent_slots(d, &M, tp);
        if (room_for_copy(gm, "draft undo")) draft_undo(d, &M);
        if (room_for_copy(gm, "odd max_rows")) odd_rows(d, &M);
        if (room_for_copy(gm, "taps")) taps_check(d, &M, tp);
        if (room_for_copy(gm, "DFlash draft")) dflash_draft(d, &M, tp);
        if (room_for_copy(gm, "8-bit KV")) {
            tp_kv16_ref = gm;
            kv8(d, &M, tp, toks);
            tp_kv16_ref = NULL;
        }
        const char *dv2 = getenv("DAVROS_CU_DEVICE2");
        int i0 = cu_dev_index(d), i1 = dv2 ? atoi(dv2) : i0;
        if (room_for_copy(gm, "tensor parallel")) {
            /* The mapped-host all-reduce, then (on two distinct devices,
             * where libnccl.so.2 loads) NCCL's: the same checks. */
            setenv("DAVROS_NCCL", "0", 1);
            tensor_parallel(i0, i1, &M, gm, seq, 2, 0);
            tensor_parallel(i0, i1, &M, gm, seq, 3, 0);
            unsetenv("DAVROS_NCCL");
            if (i0 != i1) tensor_parallel(i0, i1, &M, gm, seq, 2, 1);
            else printf("  (one device) tensor parallel through NCCL skipped\n");
            /* DAVROS_CU_TP4=1 on a host of 4 GPUs (review F1, F2): NCCL over 4
             * ranks, one a GPU (devices 0..3), where the ring's order follows
             * the step's rows. */
            const char *tp4 = getenv("DAVROS_CU_TP4");
            if (tp4 && *tp4 == '1') tp4_nccl(&M, gm, seq);
            tp_long_context(d, &M, gm);
        }
    }
    free(gl);
    cu_model_free(gm);
    loaded_model_free(&M);
    threadpool_destroy(tp);
    cu_dev_close(d);
    TEST_SUMMARY();
#endif
}
