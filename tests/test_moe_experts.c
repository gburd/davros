/*
 * tests/test_moe_experts.c — 2026-10-21.
 *
 *  1. q8_0_act integer row dots (Q5_0 / Q5_1 / Q8_0 x Q8_0 activations):
 *     AVX2 path == VNNI path == scalar integer reference (exact integers,
 *     float accumulation within 1e-5 relative).
 *  2. Q4_K row dot: VNNI kernel == AVX2 kernel (bits: the same integer sums
 *     and the same float steps, those of the x8 form's kernels).
 *  3. moe_experts_forward (fused two-dispatch MoE) vs the legacy per-expert
 *     path it replaced in moe_ffn.c (Q4_K gate/up batch, F32-activation
 *     Q5_0 down batch, weighted saxpy, + a Q4_K shared expert): relative L2
 *     error bounded by the Q8_0 activation rounding (< 1e-2), and the fused
 *     result is bit-identical across thread counts (rows are independent).
 *  5. moe_ffn_forward_rows (all rows of a step at once, each expert run
 *     once over the rows that picked it) gives every row the bits
 *     moe_ffn_forward gives it alone, with rows that pick different
 *     experts, rows that share experts, and a shared expert; for Q4_K/Q5_0,
 *     Q8_0 (GEMM) and Q4_K/Q6_K (multi-vector K-quant dots) experts.
 *  6. The K-quant multi-vector row dots (one row, several activations)
 *     give each activation the single-row dot's bits.
 *  7. Q5_K, Q3_K and Q2_K experts (what --fit writes) run in the fused
 *     executor: they match an F32 reference of their dequantized weights
 *     within the activation rounding, and rows at once give each row the
 *     bits it gets alone.
 *  8. F32, F16 and BF16 experts (a high-precision source) run in it too,
 *     against unquantized activations: they match the F32 reference to
 *     rounding, and the imatrix hook sees each (row, expert) use once per
 *     matrix with that use's input (x for gate and up, the hidden vector
 *     for down).
 *  9. Q8_0 experts under tn_q8_0_f32_activations (tests only) have the bits
 *     of F32 copies of their weights, one row or several.
 *  4. Router weighting options (MoEConfig gating / norm / scale): default =
 *     raw softmax probabilities (DeepSeek-V2-Lite), norm sums the selected
 *     weights to 1 (Qwen3-MoE), scale multiplies, sigmoid gating selects on
 *     sigmoid(logit).
 */
#include "test_harness.h"
#include "transformer/moe_experts.h"
#include "transformer/moe_router.h"
#include "core/moe_config.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q4k_x8.h"
#include "math/matmul_q6k.h"
#include "math/matmul_q5_0.h"
#include "math/q8_0_amx.h"
#include "math/mxfp4_amx.h"
#include "core/isa_check.h"
#include "memory/aligned_alloc.h"
#include "math/matmul_nvfp4.h"
#include "math/q8_0_act.h"
#include "transformer/mxfp4_dot.h"
#include "math/simd_dispatch.h"
#include "core/gguf_reader.h"
#include "core/gguf_quant.h"
#include "quant/kquant.h"
#include "threading/thread_pool.h"
#include "sampling/rng.h"
#include "transformer/moe_ffn.h"
#include "core/config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "transformer/dense_matmul_dispatch.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f32_to_fp16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000, exp = (u >> 23) & 0xFF, mant = u & 0x7FFFFF;
    if (exp >= 143) return (uint16_t)(sign | 0x7BFF);
    if (exp <= 112) return (uint16_t)sign;   /* no fp16 subnormals needed here */
    return (uint16_t)(sign | ((exp - 112) << 10) | (mant >> 13));
}
static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1F, mant = h & 0x3FF, bits;
    if (exp == 0) bits = sign;   /* generators below never emit subnormals */
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

/* random block of `bytes` with an fp16 scale (and optional fp16 min) */
static void fill_legacy(uint8_t *blk, int type, unsigned long long *r) {
    int bytes = type == GGUF_TYPE_Q5_0 ? 22 : type == GGUF_TYPE_Q5_1 ? 24 : 34;
    for (int i = 0; i < bytes; i++) blk[i] = (uint8_t)(rng_float(r) * 256.0f);
    uint16_t d = f32_to_fp16(0.002f + rng_float(r) * 0.02f);
    memcpy(blk, &d, 2);
    if (type == GGUF_TYPE_Q5_1) { uint16_t m = f32_to_fp16(-0.05f + rng_float(r) * 0.1f); memcpy(blk + 2, &m, 2); }
    if (type == GGUF_TYPE_Q8_0) for (int i = 2; i < 34; i++) if ((int8_t)blk[i] == -128) blk[i] = 0x81;
}

/* scalar reference: sum_b d_w * d_a * sum_i q_w[i] * q_a[i] (+ m_w * s_a) in double */
static double ref_dot(const uint8_t *row, int type, const TnQ8_0ActBlock *a, int nb) {
    double sum = 0.0;
    for (int b = 0; b < nb; b++) {
        int bytes = type == GGUF_TYPE_Q5_0 ? 22 : type == GGUF_TYPE_Q5_1 ? 24 : 34;
        const uint8_t *blk = row + (size_t)b * bytes;
        uint16_t dh; memcpy(&dh, blk, 2);
        double dw = fp16_to_f32(dh), mw = 0.0;
        long isum = 0;
        if (type == GGUF_TYPE_Q8_0) {
            for (int i = 0; i < 32; i++) isum += (long)(int8_t)blk[2 + i] * a[b].qs[i];
        } else {
            int off = type == GGUF_TYPE_Q5_1 ? 4 : 2;
            if (type == GGUF_TYPE_Q5_1) { uint16_t mh; memcpy(&mh, blk + 2, 2); mw = fp16_to_f32(mh); }
            uint32_t qh; memcpy(&qh, blk + off, 4);
            const uint8_t *qs = blk + off + 4;
            for (int j = 0; j < 32; j++) {
                int nib = j < 16 ? (qs[j] & 0x0F) : (qs[j - 16] >> 4);
                int q = nib | (int)(((qh >> j) & 1u) << 4);
                if (type == GGUF_TYPE_Q5_0) q -= 16;
                isum += (long)q * a[b].qs[j];
            }
        }
        sum += dw * a[b].d * (double)isum + mw * a[b].s;
    }
    return sum;
}

static void test_q8_0_act_dots(void) {
    unsigned long long r; rng_seed(&r, 4242);
    const int types[3] = { GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_1, GGUF_TYPE_Q8_0 };
    for (int ti = 0; ti < 3; ti++) {
        int type = types[ti];
        int bytes = type == GGUF_TYPE_Q5_0 ? 22 : type == GGUF_TYPE_Q5_1 ? 24 : 34;
        for (int nb = 1; nb <= 44; nb += 7) {
            uint8_t *row = (uint8_t *)malloc((size_t)nb * bytes);
            for (int b = 0; b < nb; b++) fill_legacy(row + (size_t)b * bytes, type, &r);
            float *x = (float *)malloc((size_t)nb * 32 * sizeof(float));
            for (int i = 0; i < nb * 32; i++) x[i] = rng_float(&r) * 4.0f - 2.0f;
            TnQ8_0ActBlock *a = (TnQ8_0ActBlock *)malloc((size_t)nb * sizeof(TnQ8_0ActBlock));
            tn_quantize_q8_0_act(a, x, nb);
            /* activation blocks reproduce x within half a quantization step */
            int qok = 1;
            for (int b = 0; b < nb; b++)
                for (int i = 0; i < 32; i++)
                    if (fabsf(a[b].qs[i] * a[b].d - x[b * 32 + i]) > 0.5001f * a[b].d + 1e-7f) qok = 0;
            TEST_ASSERT(qok, "Q8_0 activation quantization within half a step");
            double ref = ref_dot(row, type, a, nb);
            for (int v = 0; v < 2; v++) {
                const int vn = v ? tn_q8_0_act_vnni_ok() : 0;
                float got = type == GGUF_TYPE_Q5_0 ? tn_dot_q5_0_q8_0(row, a, nb, vn)
                          : type == GGUF_TYPE_Q5_1 ? tn_dot_q5_1_q8_0(row, a, nb, vn)
                          :                          tn_dot_q8_0_q8_0(row, a, nb, vn);
                TEST_ASSERT(fabs(got - ref) <= 1e-5 * (1.0 + fabs(ref)),
                            v ? "VNNI row dot matches integer reference"
                              : "AVX2/scalar row dot matches integer reference");
            }
#if TN_ARCH_RISCV
            if (type == GGUF_TYPE_Q8_0 && tn_q8_0_act_vnni_ok()) {
                float s0 = tn_dot_q8_0_q8_0(row, a, nb, 0);
                float s1 = tn_dot_q8_0_q8_0(row, a, nb, tn_q8_0_act_vnni_ok());
                TEST_ASSERT(memcmp(&s0, &s1, sizeof s0) == 0, "Q8_0 RVV dot == scalar dot (bits)");
            }
#endif
            free(row); free(x); free(a);
        }
    }
}

/* random Q4_K row block with sane fp16 d / dmin */
static void fill_q4k(uint8_t *blk, unsigned long long *r) {
    for (int i = 0; i < 144; i++) blk[i] = (uint8_t)(rng_float(r) * 256.0f);
    uint16_t d = f32_to_fp16(0.0005f + rng_float(r) * 0.002f), m = f32_to_fp16(rng_float(r) * 0.002f);
    memcpy(blk, &d, 2); memcpy(blk + 2, &m, 2);
}

static void test_q4k_vnni_matches_avx2(void) {
    unsigned long long r; rng_seed(&r, 99);
    for (int nb = 1; nb <= 11; nb += 2) {
        uint8_t *row = (uint8_t *)malloc((size_t)nb * 144);
        for (int b = 0; b < nb; b++) fill_q4k(row + (size_t)b * 144, &r);
        float *x = (float *)malloc((size_t)nb * 256 * sizeof(float));
        for (int i = 0; i < nb * 256; i++) x[i] = rng_float(&r) * 2.0f - 1.0f;
        TnQ8KActBlock *a = (TnQ8KActBlock *)malloc((size_t)nb * sizeof(TnQ8KActBlock));
        tn_quantize_q8k(a, x, nb);
        float d0 = tn_dot_q4k_row_q8k(row, a, nb, 0);
        float d1 = tn_dot_q4k_row_q8k(row, a, nb, tn_q4k_vnni_ok());
        TEST_ASSERT(memcmp(&d0, &d1, sizeof d0) == 0, "Q4_K VNNI dot == AVX2 dot (bits)");
#if TN_ARCH_RISCV
        /* The RVV dot reproduces the scalar kernel's integer sums and float
         * formula, so the two agree to the bit. */
        if (tn_q4k_vnni_ok())
            TEST_ASSERT(memcmp(&d0, &d1, sizeof d0) == 0, "Q4_K RVV dot == scalar dot (bits)");
#endif
        free(row); free(x); free(a);
    }
}

/* random Q6_K block with a sane fp16 scale */
static void fill_q6k(uint8_t *blk, unsigned long long *r) {
    for (int i = 0; i < 208; i++) blk[i] = (uint8_t)(rng_float(r) * 256.0f);
    uint16_t d = f32_to_fp16(0.001f + rng_float(r) * 0.01f);
    memcpy(blk + 208, &d, 2);
}

/* One K-quant row against 1..16 activation vectors at once == each vector
 * through the single-row dot, bit for bit, with the AVX2 and (where it
 * runs) the VNNI Q4_K kernels; 16 reaches each grouping of the VNNI multi
 * dot (8, 4 and a tail). Vector 2 has an all-zero block (the row dot skips
 * a block whose activation scale is 0), and vector 3 one past the first
 * eight blocks: the RVV four-token dots work in 8-block chunks, so 11
 * blocks reach a second, partial chunk. */
static void test_kquant_multi_dots(void) {
    unsigned long long r; rng_seed(&r, 1117);
    enum { NB = 11, NV = 16 };
    uint8_t q4[NB * 144], q6[NB * TN_Q6K_BYTES];
    for (int b = 0; b < NB; b++) { fill_q4k(q4 + b * 144, &r); fill_q6k(q6 + b * TN_Q6K_BYTES, &r); }
    static TnQ8KActBlock a[NV][NB];
    float x[NB * 256];
    for (int v = 0; v < NV; v++) {
        for (int i = 0; i < NB * 256; i++) x[i] = rng_float(&r) * 2.0f - 1.0f;
        if (v == 2) memset(x + 256, 0, 256 * sizeof(float));
        if (v == 3) memset(x + 9 * 256, 0, 256 * sizeof(float));
        tn_quantize_q8k(a[v], x, NB);
    }
    const TnQ8KActBlock *ap[NV];
    for (int v = 0; v < NV; v++) ap[v] = a[v];
    int ok4 = 1, ok6 = 1;
    for (int n = 1; n <= NV; n++) {
        float m4[NV], m6[NV];
        tn_dot_q6k_row_q8k_multi(q6, ap, n, NB, m6);
        for (int vq = 0; vq <= tn_q4k_vnni_ok(); vq++) {
            tn_dot_q4k_row_q8k_multi(q4, ap, n, NB, vq, m4);
            for (int v = 0; v < n; v++) {
                float s4 = tn_dot_q4k_row_q8k(q4, ap[v], NB, vq);
                if (memcmp(&s4, &m4[v], sizeof s4) != 0) ok4 = 0;
            }
        }
        for (int v = 0; v < n; v++) {
            float s6 = tn_dot_q6k_row_q8k(q6, ap[v], NB);
            if (memcmp(&s6, &m6[v], sizeof s6) != 0) ok6 = 0;
        }
    }
    TEST_ASSERT(ok4, "Q4_K row x n vectors == the row dot per vector (bits)");
    TEST_ASSERT(ok6, "Q6_K row x n vectors == the row dot per vector (bits)");
}

/* ── fused executor vs legacy path ─────────────────────────────────────── */
#define DIM   512
#define EH    96      /* routed expert hidden: multiple of 32, not of 256 */
#define SH    256     /* shared expert hidden: multiple of 256 (Q4_K down) */
#define NEXP  8
#define TOPK  3

static void test_fused_matches_legacy(void) {
    unsigned long long r; rng_seed(&r, 2026);
    const int nb_dim = DIM / 256;
    const size_t q4row = (size_t)nb_dim * 144, q5row = (size_t)(EH / 32) * 22;
    uint8_t *g = (uint8_t *)malloc(q4row * EH * NEXP), *u = (uint8_t *)malloc(q4row * EH * NEXP);
    uint8_t *dn = (uint8_t *)malloc(q5row * DIM * NEXP);
    for (int i = 0; i < EH * NEXP * nb_dim; i++) { fill_q4k(g + (size_t)i * 144, &r); fill_q4k(u + (size_t)i * 144, &r); }
    for (int i = 0; i < DIM * NEXP * (EH / 32); i++) fill_legacy(dn + (size_t)i * 22, GGUF_TYPE_Q5_0, &r);
    /* shared expert: Q4_K gate/up (SH x DIM) and Q4_K down (DIM x SH) */
    uint8_t *sg = (uint8_t *)malloc(q4row * SH), *su = (uint8_t *)malloc(q4row * SH);
    uint8_t *sd = (uint8_t *)malloc((size_t)(SH / 256) * 144 * DIM);
    for (int i = 0; i < SH * nb_dim; i++) { fill_q4k(sg + (size_t)i * 144, &r); fill_q4k(su + (size_t)i * 144, &r); }
    for (int i = 0; i < DIM * (SH / 256); i++) fill_q4k(sd + (size_t)i * 144, &r);

    float x[DIM];
    for (int i = 0; i < DIM; i++) x[i] = rng_float(&r) * 2.0f - 1.0f;
    const int sel[TOPK] = { 5, 1, 6 };
    const float sc[TOPK] = { 0.5f, 0.3f, 0.2f };

    /* legacy: exactly what moe_ffn.c did before 2026-10-21 */
    float ref[DIM]; memset(ref, 0, sizeof(ref));
    {
        TnQ8KActBlock acts[DIM / 256];
        tn_quantize_q8k(acts, x, nb_dim);
        float gb[TOPK][EH], ub[TOPK][EH], db[TOPK][DIM];
        float *gp[TOPK], *up[TOPK], *dp[TOPK];
        const uint8_t *w1[TOPK], *w3[TOPK], *w2[TOPK];
        for (int k = 0; k < TOPK; k++) {
            gp[k] = gb[k]; up[k] = ub[k]; dp[k] = db[k];
            w1[k] = g + (size_t)sel[k] * q4row * EH;
            w3[k] = u + (size_t)sel[k] * q4row * EH;
            w2[k] = dn + (size_t)sel[k] * q5row * DIM;
        }
        parallel_matmul_q4k_batch_preq(gp, acts, w1, DIM, EH, TOPK, NULL);
        parallel_matmul_q4k_batch_preq(up, acts, w3, DIM, EH, TOPK, NULL);
        for (int k = 0; k < TOPK; k++) { tn_silu(gp[k], EH); tn_vec_mul(gp[k], gp[k], up[k], EH); }
        parallel_matmul_q5_0_batch(dp, gp, w2, EH, DIM, TOPK, NULL);
        for (int k = 0; k < TOPK; k++) tn_vec_saxpy(ref, sc[k], dp[k], DIM);
        float hs[SH], hs2[SH], so[DIM];
        parallel_matmul_q4k_preq(hs, acts, sg, DIM, SH, NULL);
        parallel_matmul_q4k_preq(hs2, acts, su, DIM, SH, NULL);
        tn_silu(hs, SH); tn_vec_mul(hs, hs, hs2, SH);
        parallel_matmul_q4k(so, hs, sd, SH, DIM, NULL);
        tn_vec_saxpy(ref, 1.0f, so, DIM);
    }

    TnMoEExpertJob jobs[TOPK + 1];
    for (int k = 0; k < TOPK; k++) {
        TnMoEExpertJob j = { g + (size_t)sel[k] * q4row * EH, u + (size_t)sel[k] * q4row * EH,
                             dn + (size_t)sel[k] * q5row * DIM,
                             GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K, GGUF_TYPE_Q5_0, EH, sc[k], NULL, NULL, NULL };
        TEST_ASSERT(moe_experts_job_ok(&j, DIM), "routed job supported");
        jobs[k] = j;
    }
    TnMoEExpertJob sj = { sg, su, sd, GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K, SH, 1.0f, NULL, NULL, NULL };
    TEST_ASSERT(moe_experts_job_ok(&sj, DIM), "shared job supported");
    jobs[TOPK] = sj;
    TnMoEExpertJob bad = sj; bad.down_type = GGUF_TYPE_Q4_K; bad.hdim = EH;  /* 96 % 256 != 0 */
    TEST_ASSERT(!moe_experts_job_ok(&bad, DIM), "K-quant down with hdim % 256 != 0 rejected");

    float out1[DIM], out3[DIM];
    memset(out1, 0, sizeof(out1));
    TEST_ASSERT(moe_experts_forward(out1, x, jobs, TOPK + 1, DIM, 0, NULL) == 0, "fused forward (1 thread)");
    ThreadPool *tp = threadpool_create(3);
    memset(out3, 0, sizeof(out3));
    TEST_ASSERT(moe_experts_forward(out3, x, jobs, TOPK + 1, DIM, 0, tp) == 0, "fused forward (3 threads)");
    threadpool_destroy(tp);
    TEST_ASSERT(memcmp(out1, out3, sizeof(out1)) == 0, "fused result independent of thread count");

    double num = 0, den = 0;
    for (int i = 0; i < DIM; i++) { num += (double)(out1[i] - ref[i]) * (out1[i] - ref[i]); den += (double)ref[i] * ref[i]; }
    double rel = sqrt(num / (den > 0 ? den : 1));
    printf("  fused vs legacy relative L2 error: %.3e (out[0]=%g ref[0]=%g)\n", rel, out1[0], ref[0]);
    TEST_ASSERT(den > 0 && rel < 1e-2, "fused MoE matches the legacy path within activation-quant error");

    /* accumulate semantics: out += result */
    float out_acc[DIM];
    for (int i = 0; i < DIM; i++) out_acc[i] = 1.0f;
    moe_experts_forward(out_acc, x, jobs, TOPK + 1, DIM, 0, NULL);
    int acc_ok = 1;
    for (int i = 0; i < DIM; i++) if (fabsf(out_acc[i] - (out1[i] + 1.0f)) > 1e-4f * (1.0f + fabsf(out1[i]))) acc_ok = 0;
    TEST_ASSERT(acc_ok, "fused forward accumulates into out");

    free(g); free(u); free(dn); free(sg); free(su); free(sd);
}

/* ── several rows through the MoE FFN at once ──────────────────────────── */

/* A one-layer MoE model of fused types: NEXP routed experts (kind 0: Q4_K
 * gate/up and Q5_0 down, width EH; kind 1: all Q8_0, width EH; kind 2:
 * Q4_K gate/up and Q6_K down, width SH, Mixtral's Q4_K_M mix), an optional
 * Q4_K shared expert of width SH, a random F32 router, softmax gating with
 * renormalized top-TOPK weights. Q8_0 experts with 4 or more rows run as
 * GEMMs (the tile and AMX kernels), K-quant experts with 2 or more as
 * multi-vector row dots. */
typedef struct {
    Config cfg;
    MoEConfig mc;
    TransformerWeights w;
    uint8_t *g, *u, *dn, *sg, *su, *sd;
    float *router, *norm;
    float *sh_gate;           /* the shared expert's sigmoid gate (Qwen2-MoE) */
    float *sh_gate_layers[1];
    int sh_type[3];
} RowsModel;

static void rows_model_build(RowsModel *m, int with_shared, int kind, unsigned long long *r) {
    const int q8 = kind == 1, q6 = kind == 2, eh = q6 ? SH : EH;
    memset(m, 0, sizeof(*m));
    m->cfg.dim = DIM; m->cfg.hidden_dim = eh; m->cfg.n_layers = 1; m->cfg.n_heads = 4;
    m->cfg.n_kv_heads = 4; m->cfg.vocab_size = 8; m->cfg.seq_len = 8; m->cfg.rms_norm_eps = 1e-5f;
    moe_config_init_dense(&m->mc);
    m->mc.is_moe = true;
    m->mc.num_experts = NEXP;
    m->mc.num_experts_per_tok = TOPK;
    m->mc.expert_hidden_dim = eh;
    m->mc.expert_gating_func = MOE_GATING_SOFTMAX;
    m->mc.expert_weights_norm = 1;
    const int nb_dim = DIM / 256;
    const size_t q4row = (size_t)nb_dim * 144;
    const size_t gurow = q8 ? (size_t)(DIM / 32) * 34 : q4row;
    const size_t dnrow = q6 ? (size_t)(eh / 256) * TN_Q6K_BYTES : (size_t)(eh / 32) * (q8 ? 34 : 22);
    m->g = (uint8_t *)malloc(gurow * eh * NEXP);
    m->u = (uint8_t *)malloc(gurow * eh * NEXP);
    m->dn = (uint8_t *)malloc(dnrow * DIM * NEXP);
    if (q6) {
        for (int i = 0; i < eh * NEXP * nb_dim; i++) { fill_q4k(m->g + (size_t)i * 144, r); fill_q4k(m->u + (size_t)i * 144, r); }
        for (int i = 0; i < DIM * NEXP * (eh / 256); i++) fill_q6k(m->dn + (size_t)i * TN_Q6K_BYTES, r);
    } else if (q8) {
        for (int i = 0; i < EH * NEXP * (DIM / 32); i++) {
            fill_legacy(m->g + (size_t)i * 34, GGUF_TYPE_Q8_0, r);
            fill_legacy(m->u + (size_t)i * 34, GGUF_TYPE_Q8_0, r);
        }
        for (int i = 0; i < DIM * NEXP * (EH / 32); i++) fill_legacy(m->dn + (size_t)i * 34, GGUF_TYPE_Q8_0, r);
    } else {
        for (int i = 0; i < EH * NEXP * nb_dim; i++) { fill_q4k(m->g + (size_t)i * 144, r); fill_q4k(m->u + (size_t)i * 144, r); }
        for (int i = 0; i < DIM * NEXP * (EH / 32); i++) fill_legacy(m->dn + (size_t)i * 22, GGUF_TYPE_Q5_0, r);
    }
    m->router = (float *)malloc(sizeof(float) * DIM * NEXP);
    for (int i = 0; i < DIM * NEXP; i++) m->router[i] = rng_float(r) * 0.2f - 0.1f;
    m->norm = (float *)malloc(sizeof(float) * DIM);
    for (int i = 0; i < DIM; i++) m->norm[i] = 0.5f + rng_float(r);

    TransformerWeights *w = &m->w;
    weights_alloc_pointers(w, &m->cfg);
    w->rms_ffn_weight[0] = m->norm;
    w->has_expert_quant = true;
    w->expert_w13_quant_type = q8 ? GGUF_TYPE_Q8_0 : GGUF_TYPE_Q4_K;
    w->expert_w2_quant_type = q8 ? GGUF_TYPE_Q8_0 : q6 ? GGUF_TYPE_Q6_K : GGUF_TYPE_Q5_0;
    w->moe_gate_w = (tn_i8 **)calloc(1, sizeof(tn_i8 *));
    w->moe_w1 = (tn_i8 ***)calloc(1, sizeof(tn_i8 **));
    w->moe_w2 = (tn_i8 ***)calloc(1, sizeof(tn_i8 **));
    w->moe_w3 = (tn_i8 ***)calloc(1, sizeof(tn_i8 **));
    w->moe_gate_w[0] = (tn_i8 *)m->router;
    w->moe_w1[0] = (tn_i8 **)calloc(NEXP, sizeof(tn_i8 *));
    w->moe_w2[0] = (tn_i8 **)calloc(NEXP, sizeof(tn_i8 *));
    w->moe_w3[0] = (tn_i8 **)calloc(NEXP, sizeof(tn_i8 *));
    for (int e = 0; e < NEXP; e++) {
        w->moe_w1[0][e] = (tn_i8 *)(m->g + (size_t)e * gurow * eh);
        w->moe_w3[0][e] = (tn_i8 *)(m->u + (size_t)e * gurow * eh);
        w->moe_w2[0][e] = (tn_i8 *)(m->dn + (size_t)e * dnrow * DIM);
    }
    if (!with_shared) return;
    m->mc.n_shared_experts = 1;
    m->mc.shared_expert_hidden_dim = SH;
    if (with_shared == 2) {   /* Q8_0 throughout (Qwen3.5/3.6-MoE's shared expert) */
        const size_t gr = (size_t)(DIM / 32) * 34, dr = (size_t)(SH / 32) * 34;
        m->sg = (uint8_t *)malloc(gr * SH);
        m->su = (uint8_t *)malloc(gr * SH);
        m->sd = (uint8_t *)malloc(dr * DIM);
        for (int i = 0; i < SH * (DIM / 32); i++) {
            fill_legacy(m->sg + (size_t)i * 34, GGUF_TYPE_Q8_0, r);
            fill_legacy(m->su + (size_t)i * 34, GGUF_TYPE_Q8_0, r);
        }
        for (int i = 0; i < DIM * (SH / 32); i++)
            fill_legacy(m->sd + (size_t)i * 34, GGUF_TYPE_Q8_0, r);
    } else {
        m->sg = (uint8_t *)malloc(q4row * SH);
        m->su = (uint8_t *)malloc(q4row * SH);
        m->sd = (uint8_t *)malloc((size_t)(SH / 256) * 144 * DIM);
        for (int i = 0; i < SH * nb_dim; i++) {
            fill_q4k(m->sg + (size_t)i * 144, r);
            fill_q4k(m->su + (size_t)i * 144, r);
        }
        for (int i = 0; i < DIM * (SH / 256); i++) fill_q4k(m->sd + (size_t)i * 144, r);
    }
    w->moe_shared_w1 = (tn_i8 **)calloc(1, sizeof(tn_i8 *));
    w->moe_shared_w2 = (tn_i8 **)calloc(1, sizeof(tn_i8 *));
    w->moe_shared_w3 = (tn_i8 **)calloc(1, sizeof(tn_i8 *));
    w->moe_shared_w1[0] = (tn_i8 *)m->sg;
    w->moe_shared_w3[0] = (tn_i8 *)m->su;
    w->moe_shared_w2[0] = (tn_i8 *)m->sd;
    for (int i = 0; i < 3; i++) m->sh_type[i] = with_shared == 2 ? GGUF_TYPE_Q8_0 : GGUF_TYPE_Q4_K;
    m->sh_gate = (float *)malloc(sizeof(float) * DIM);
    for (int i = 0; i < DIM; i++) m->sh_gate[i] = rng_float(r) - 0.5f;
    m->sh_gate_layers[0] = m->sh_gate;
    w->moe_shared_gate = m->sh_gate_layers;
    w->shared_w1_type_per_layer = &m->sh_type[0];
    w->shared_w2_type_per_layer = &m->sh_type[1];
    w->shared_w3_type_per_layer = &m->sh_type[2];
}

static void rows_model_free(RowsModel *m) {
    TransformerWeights *w = &m->w;
    free(w->moe_w1[0]); free(w->moe_w2[0]); free(w->moe_w3[0]);
    free(w->moe_gate_w); free(w->moe_w1); free(w->moe_w2); free(w->moe_w3);
    free(w->moe_shared_w1); free(w->moe_shared_w2); free(w->moe_shared_w3);
    free(m->sh_gate);
    w->moe_shared_gate = NULL;
    w->shared_w1_type_per_layer = w->shared_w2_type_per_layer = w->shared_w3_type_per_layer = NULL;
    weights_free_pointers(w);
    free(m->g); free(m->u); free(m->dn); free(m->sg); free(m->su); free(m->sd);
    free(m->router); free(m->norm);
}

/* N rows through moe_ffn_forward_rows vs each row through moe_ffn_forward:
 * the same bits. Returns the number of distinct experts the rows picked (a
 * check that the rows do not all pick the same ones). */
static int check_rows(RowsModel *m, int n, ThreadPool *tp, unsigned long long *r, int *same) {
    SpecBatchScratch sb;
    RunState s;
    float *x0 = (float *)malloc(sizeof(float) * (size_t)n * DIM);
    for (int i = 0; i < n * DIM; i++) x0[i] = rng_float(r) * 2.0f - 1.0f;
    *same = spec_batch_scratch_alloc(&sb, &m->cfg, n) == TN_OK &&
            run_state_alloc(&s, &m->cfg, m->cfg.seq_len) == TN_OK;
    if (!*same) { free(x0); return 0; }
    memcpy(sb.x, x0, sizeof(float) * (size_t)n * DIM);
    *same = moe_ffn_forward_rows(&sb, n, &m->w, &m->cfg, &m->mc, 0, tp) == 0;
    unsigned char seen[NEXP] = { 0 };
    for (int k = 0; k < n; k++) {
        memcpy(s.x, x0 + (size_t)k * DIM, sizeof(float) * DIM);
        moe_ffn_forward(&s, &m->w, &m->cfg, &m->mc, 0, tp);
        if (*same && memcmp(s.x, sb.x + (size_t)k * DIM, sizeof(float) * DIM) != 0) {
            printf("    %d rows: row %d differs from moe_ffn_forward alone\n", n, k);
            *same = 0;
        }
        /* the router's choice for this row, recomputed */
        float sc[NEXP], ss[TOPK];
        int sel[TOPK];
        const MoERouterOpts o = { MOE_GATING_SOFTMAX, 1, 0.0f, NULL, NULL, 0, 0 };
        moe_router_forward_opts(sc, sel, ss, s.xb, m->router, DIM, NEXP, TOPK, &o, NULL);
        for (int i = 0; i < TOPK; i++) seen[sel[i]] = 1;
    }
    int distinct = 0;
    for (int e = 0; e < NEXP; e++) distinct += seen[e];
    run_state_free(&s);
    spec_batch_scratch_free(&sb);
    free(x0);
    return distinct;
}

/* moe_ffn_forward_rows_partial (the GPU's hot-expert cache): with nothing
 * skipped, the bits of moe_ffn_forward_rows and the router's picks; with
 * one expert skipped, each row's result less the full one is that
 * expert's weighted output alone (the rows that did not pick it are
 * unchanged), within float rounding of the pick order. */
static void test_rows_partial(void) {
    unsigned long long r; rng_seed(&r, 317);
    ThreadPool *tp = threadpool_create(3);
    RowsModel m;
    rows_model_build(&m, 1, 0, &r);
    enum { N = 6 };
    SpecBatchScratch a, b;
    float *x0 = (float *)malloc(sizeof(float) * N * DIM);
    int pick[N * TOPK], pick2[N * TOPK];
    float wgt[N * TOPK], wgt2[N * TOPK];
    unsigned char none[NEXP] = { 0 }, skip[NEXP] = { 0 };
    int ok = spec_batch_scratch_alloc(&a, &m.cfg, N) == TN_OK &&
             spec_batch_scratch_alloc(&b, &m.cfg, N) == TN_OK && x0;
    for (int i = 0; ok && i < N * DIM; i++) x0[i] = rng_float(&r) * 2.0f - 1.0f;
    if (ok) {
        memcpy(a.x, x0, sizeof(float) * N * DIM);
        memcpy(b.x, x0, sizeof(float) * N * DIM);
        ok = moe_ffn_forward_rows(&a, N, &m.w, &m.cfg, &m.mc, 0, tp) == 0 &&
             moe_ffn_forward_rows_partial(&b, N, &m.w, &m.cfg, &m.mc, 0, tp, none, pick, wgt) == 0;
    }
    TEST_ASSERT(ok && memcmp(a.x, b.x, sizeof(float) * N * DIM) == 0,
                "nothing skipped: the bits of moe_ffn_forward_rows");
    /* The expert row 0 picked first: skip it. */
    int e = ok ? pick[0] : 0, with = 0;
    skip[e] = 1;
    memcpy(b.x, x0, sizeof(float) * N * DIM);
    ok = ok && moe_ffn_forward_rows_partial(&b, N, &m.w, &m.cfg, &m.mc, 0, tp, skip, pick2,
                                            wgt2) == 0;
    TEST_ASSERT(ok && memcmp(pick, pick2, sizeof(pick)) == 0 && memcmp(wgt, wgt2, sizeof(wgt)) == 0,
                "a skip does not change the picks or weights reported");
    double worst_off = 0, gap_on = 0;
    for (int k = 0; ok && k < N; k++) {
        int picked = 0;
        for (int i = 0; i < TOPK; i++) picked |= pick[k * TOPK + i] == e;
        with += picked;
        double d = 0;
        for (int j = 0; j < DIM; j++) d += fabs((double)a.x[k * DIM + j] - b.x[k * DIM + j]);
        if (picked) gap_on += d;
        else if (d > worst_off) worst_off = d;
    }
    printf("  expert %d skipped: %d of %d rows picked it; their sum moved %.3g, the others %.3g\n",
           e, with, N, gap_on, worst_off);
    TEST_ASSERT(ok && worst_off == 0 && gap_on > 0,
                "a skipped expert changes exactly the rows that picked it");
    spec_batch_scratch_free(&a);
    spec_batch_scratch_free(&b);
    free(x0);
    rows_model_free(&m);
    threadpool_destroy(tp);
}

/* The MoE split's cache with the host's bits (row 5-245): some experts'
 * picks run "elsewhere" (moe_expert_reference: the arithmetic a device
 * reproduces), handed back through TnMoEExternal and summed by the
 * executor. moe_ffn_forward_rows_ext gives the bits of moe_ffn_forward_rows
 * for 1, 6 and 40 rows (40: every expert with several uses, the K-quant
 * multi-vector dots), Q5_0 and Q6_K down, with and without a shared expert;
 * the launch gets the rows' Q8_K activations (the reference's) and the
 * external picks grouped by expert, rows ascending; a wrong external
 * output changes exactly the row of that pick. The references are made
 * before the calls: launch and wait must not run the executor. */
typedef struct {
    const float *ref;      /* [N][NEXP + 1][DIM] each row's output of each expert, shared last */
    const unsigned char *xq_ref;   /* [N] rows of the reference's Q8_K activations */
    const unsigned char *x0_ref;   /* [N] rows of its Q8_0 activations (the shared expert's) */
    float *y;              /* [N * (TOPK + 1)][DIM] what wait returns */
    int n_launch, n_wait, n_ext, bad, flip, n_shared;
} ExtRun;

static int ext_test_launch(void *arg, const TnMoEExtActs *acts, int n_ext, const int *expert,
                           const int *row) {
    ExtRun *x = (ExtRun *)arg;
    const size_t xq_row = acts->xq_row, x0_row = acts->x0_row;
    x->n_launch++;
    x->n_ext = n_ext;
    x->bad |= xq_row != sizeof(TnQ8KActBlock) * (DIM / 256);
    x->bad |= x0_row != sizeof(TnQ8_0ActBlock) * (DIM / 32);
    for (int i = 0; i < n_ext; i++) {
        if (i > 0 && (expert[i] < expert[i - 1] ||
                      (expert[i] == expert[i - 1] && row[i] <= row[i - 1])))
            x->bad |= 2;
        if (expert[i] == NEXP) {   /* the shared expert reads the Q8_0 rows */
            x->n_shared++;
            if (!acts->x0 || memcmp((const char *)acts->x0 + (size_t)row[i] * x0_row,
                                    x->x0_ref + (size_t)row[i] * x0_row, x0_row) != 0)
                x->bad |= 8;
        } else if (memcmp((const char *)acts->xq + (size_t)row[i] * xq_row,
                          x->xq_ref + (size_t)row[i] * xq_row, xq_row) != 0) {
            x->bad |= 4;
        }
        memcpy(x->y + (size_t)i * DIM,
               x->ref + ((size_t)row[i] * (NEXP + 1) + (size_t)expert[i]) * DIM,
               sizeof(float) * DIM);
    }
    if (!x->n_shared && acts->x0) x->bad |= 16;   /* Q8_0 rows only for a shared pick */
    if (x->flip && n_ext > 0) x->y[0] += 1.0f;
    return 0;
}

static const float *ext_test_wait(void *arg) {
    ExtRun *x = (ExtRun *)arg;
    x->n_wait++;
    return x->y;
}

/* A launch that records nothing and a wait of zeros: one call of it leaves
 * the normed rows in the scratch's xb, which the references are made from. */
static int ext_nop_launch(void *arg, const TnMoEExtActs *acts, int n_ext, const int *expert,
                          const int *row) {
    (void)arg; (void)acts; (void)n_ext; (void)expert; (void)row;
    return 0;
}

static const float *ext_zero_wait(void *arg) { return (const float *)arg; }

static void test_rows_external(void) {
    unsigned long long r; rng_seed(&r, 523);
    ThreadPool *tp = threadpool_create(3);
    enum { N = 40 };
    const size_t xq_row = sizeof(TnQ8KActBlock) * (DIM / 256);
    const size_t x0_row = sizeof(TnQ8_0ActBlock) * (DIM / 32);
    for (int kind = 0; kind < 4; kind++) {
        /* kind 0: Q4_K/Q5_0 with a shared expert; 1: the same without; 2: Q6_K down;
         * 3: kind 0 with a Q8_0 shared expert, which runs elsewhere too (row 5-305). */
        RowsModel m;
        rows_model_build(&m, kind == 0 ? 1 : kind == 3 ? 2 : 0, kind == 2 ? 2 : 0, &r);
        const int shx = kind == 3;
        SpecBatchScratch a, b;
        float *x0 = (float *)malloc(sizeof(float) * N * DIM);
        float *y = (float *)calloc((size_t)N * (TOPK + 1) * DIM, sizeof(float));
        float *ref = (float *)malloc(sizeof(float) * N * (NEXP + 1) * DIM);
        unsigned char *xq_ref = (unsigned char *)malloc(xq_row * N);
        unsigned char *x0_ref = (unsigned char *)malloc(x0_row * N);
        int ok = spec_batch_scratch_alloc(&a, &m.cfg, N) == TN_OK &&
                 spec_batch_scratch_alloc(&b, &m.cfg, N) == TN_OK && x0 && y && ref && xq_ref &&
                 x0_ref;
        for (int i = 0; ok && i < N * DIM; i++) x0[i] = rng_float(&r) * 2.0f - 1.0f;
        unsigned char ext_of[NEXP + 1];
        for (int e = 0; e < NEXP; e++) ext_of[e] = (unsigned char)(e % 3 == 1);
        ext_of[NEXP] = (unsigned char)shx;
        for (int n = 1; ok && n <= N; n = n == 1 ? 6 : n == 6 ? N : N + 1) {
            int pick[N * TOPK];
            float wgt[N * TOPK];
            /* The normed rows (b.xb after a call), then every row's output
             * of every expert on the reference's kernels (the shared one's
             * through moe_ffn_expert_reference, its Q8_0 rows with it). */
            memcpy(b.x, x0, sizeof(float) * (size_t)n * DIM);
            const TnMoEExternal nop = { ext_of, ext_nop_launch, ext_zero_wait, y, 0 };
            ok = moe_ffn_forward_rows_ext(&b, n, &m.w, &m.cfg, &m.mc, 0, tp, &nop, pick, wgt) == 0;
            for (int e = 0; ok && e < NEXP; e++) {
                TnMoEExpertJob job = { (const uint8_t *)m.w.moe_w1[0][e],
                                       (const uint8_t *)m.w.moe_w3[0][e],
                                       (const uint8_t *)m.w.moe_w2[0][e], m.w.expert_w13_quant_type,
                                       m.w.expert_w13_quant_type, m.w.expert_w2_quant_type,
                                       m.mc.expert_hidden_dim, 1.0f, NULL, NULL, NULL };
                for (int k = 0; ok && k < n; k++)
                    ok = moe_expert_reference(&job, b.xb + (size_t)k * DIM, 1, DIM, 0,
                                              xq_ref + (size_t)k * xq_row,
                                              ref + ((size_t)k * (NEXP + 1) + (size_t)e) * DIM) ==
                         0;
            }
            for (int k = 0; ok && shx && k < n; k++)
                ok = moe_ffn_expert_reference(&m.w, &m.cfg, &m.mc, 0, NEXP, b.xb + (size_t)k * DIM,
                                              1, x0_ref + (size_t)k * x0_row,
                                              ref + ((size_t)k * (NEXP + 1) + NEXP) * DIM) == 0;
            memcpy(a.x, x0, sizeof(float) * (size_t)n * DIM);
            memcpy(b.x, x0, sizeof(float) * (size_t)n * DIM);
            ExtRun xr = { ref, xq_ref, x0_ref, y, 0, 0, 0, 0, 0, 0 };
            const TnMoEExternal ext = { ext_of, ext_test_launch, ext_test_wait, &xr, shx };
            ok = ok && moe_ffn_forward_rows(&a, n, &m.w, &m.cfg, &m.mc, 0, tp) == 0 &&
                 moe_ffn_forward_rows_ext(&b, n, &m.w, &m.cfg, &m.mc, 0, tp, &ext, pick, wgt) == 0;
            int want = shx ? n : 0;
            for (int i = 0; ok && i < n * TOPK; i++) want += ext_of[pick[i]];
            printf("  kind %d, %d rows: %d of %d picks external (%d shared)\n", kind, n, xr.n_ext,
                   n * TOPK + (shx ? n : 0), xr.n_shared);
            TEST_ASSERT(ok && xr.n_launch == 1 && xr.n_wait == 1 && xr.n_ext == want && want > 0 &&
                        xr.n_shared == (shx ? n : 0) && xr.bad == 0, "one launch and one wait, "
                        "the external picks in order, the host's activations");
            TEST_ASSERT(ok && memcmp(a.x, b.x, sizeof(float) * (size_t)n * DIM) == 0,
                        "external picks summed by the host: the bits of moe_ffn_forward_rows");
            /* A wrong external output (the planted mismatch) moves exactly
             * the row of the first external pick. */
            memcpy(b.x, x0, sizeof(float) * (size_t)n * DIM);
            xr.flip = 1;
            ok = ok && moe_ffn_forward_rows_ext(&b, n, &m.w, &m.cfg, &m.mc, 0, tp, &ext, pick,
                                                wgt) == 0;
            int moved = 0;
            for (int k = 0; ok && k < n; k++)
                moved += memcmp(a.x + (size_t)k * DIM, b.x + (size_t)k * DIM,
                                sizeof(float) * DIM) != 0;
            TEST_ASSERT(ok && moved == 1, "a wrong external output changes one row");
        }
        spec_batch_scratch_free(&a);
        spec_batch_scratch_free(&b);
        free(x0);
        free(y);
        free(ref);
        free(xq_ref);
        free(x0_ref);
        rows_model_free(&m);
    }
    threadpool_destroy(tp);
}

/* GPT-OSS experts: MXFP4 gate/up/down with biases and the clamped SwiGLU,
 * one row and three rows, against an F32 reference of the dequantized
 * weights (llama.cpp's graph: up/gate + bias, swiglu_oai, down + bias, times
 * the routing weight). The MXFP4 dot also matches the dequantized row dotted
 * with the dequantized Q8_0 activation, which pins the kernel's layout. */
static void test_gpt_oss_experts(void) {
    enum { GD = 64, GH = 96, GE = 3 };
    unsigned long long r; rng_seed(&r, 39);
    const size_t gr = (size_t)(GD / 32) * TN_MXFP4_BYTES, dr = (size_t)(GH / 32) * TN_MXFP4_BYTES;
    uint8_t *g = (uint8_t *)malloc(gr * GH * GE), *u = (uint8_t *)malloc(gr * GH * GE);
    uint8_t *dn = (uint8_t *)malloc(dr * GD * GE);
    float *bg = (float *)malloc(sizeof(float) * GH * GE), *bu = (float *)malloc(sizeof(float) * GH * GE);
    float *bd = (float *)malloc(sizeof(float) * GD * GE);
    /* exponents near 127 so values stay O(1); the gate's spread makes the
     * clamp at 7 bite on some outputs */
    for (size_t i = 0; i < gr * GH * GE; i++) {
        g[i] = (i % TN_MXFP4_BYTES == 0) ? (uint8_t)(124 + (unsigned)(rng_float(&r) * 256.0f) % 4) : (uint8_t)(unsigned)(rng_float(&r) * 256.0f);
        u[i] = (i % TN_MXFP4_BYTES == 0) ? (uint8_t)(123 + (unsigned)(rng_float(&r) * 256.0f) % 3) : (uint8_t)(unsigned)(rng_float(&r) * 256.0f);
    }
    for (size_t i = 0; i < dr * GD * GE; i++)
        dn[i] = (i % TN_MXFP4_BYTES == 0) ? (uint8_t)(122 + (unsigned)(rng_float(&r) * 256.0f) % 3) : (uint8_t)(unsigned)(rng_float(&r) * 256.0f);
    for (int i = 0; i < GH * GE; i++) { bg[i] = rng_float(&r) - 0.5f; bu[i] = rng_float(&r) - 0.5f; }
    for (int i = 0; i < GD * GE; i++) bd[i] = rng_float(&r) - 0.5f;

    /* the dot against its definition */
    {
        float x[GD], wrow[GD], xq[GD];
        for (int i = 0; i < GD; i++) x[i] = rng_float(&r) * 4.0f - 2.0f;
        TnQ8_0ActBlock a[GD / 32];
        tn_quantize_q8_0_act(a, x, GD / 32);
        for (int b = 0; b < GD / 32; b++)
            for (int j = 0; j < 32; j++) xq[b * 32 + j] = a[b].d * (float)a[b].qs[j];
        tn_dequant_mxfp4(wrow, g, GD);
        float want = 0.0f;
        for (int i = 0; i < GD; i++) want += wrow[i] * xq[i];
        float got = tn_dot_mxfp4_q8_0(g, a, GD / 32, tn_q8_0_act_vnni_ok());
        TEST_ASSERT(fabsf(got - want) <= 1e-4f * (fabsf(want) + 1.0f), "MXFP4 x Q8_0 dot = dequantized dot");
    }

    /* The VNNI form the host runs has the AVX2 form's bits, over rows whose
     * blocks take every E8M0 byte (0 and 1 are subnormal scales) and codes
     * of both signs. */
    {
        enum { NBK = 8 };
        uint8_t row[NBK * TN_MXFP4_BYTES];
        float x[NBK * 32];
        TnQ8_0ActBlock a[NBK];
        int same = 1;
        const int vnni = tn_q8_0_act_vnni_ok();
        for (int e0 = 0; e0 < 256; e0 += NBK) {
            for (int i = 0; i < NBK * TN_MXFP4_BYTES; i++)
                row[i] = (uint8_t)(unsigned)(rng_float(&r) * 256.0f);
            for (int b = 0; b < NBK; b++) row[b * TN_MXFP4_BYTES] = (uint8_t)(e0 + b);
            for (int i = 0; i < NBK * 32; i++) x[i] = rng_float(&r) * 8.0f - 4.0f;
            tn_quantize_q8_0_act(a, x, NBK);
            const float v0 = tn_dot_mxfp4_q8_0(row, a, NBK, 0);
            const float v1 = tn_dot_mxfp4_q8_0(row, a, NBK, vnni);
            same &= memcmp(&v0, &v1, sizeof(v0)) == 0;
        }
        char msg[120];
        snprintf(msg, sizeof(msg), "MXFP4 dot: VNNI form %d = AVX2 form, bit for bit, every E8M0 "
                 "scale", vnni);
        TEST_ASSERT(same, msg);
        /* The multi-use dot (an expert's uses in one pass over its row)
         * gives each use the row dot's bits, at 1 to 9 uses (past one
         * register pass of uses) and on either form. */
        enum { NU = 9 };
        TnQ8_0ActBlock au[NU][NBK];
        const TnQ8_0ActBlock *ap[NU];
        /* A row of ordinary scales (2^-4 to 2^3): the sweep's last row has
         * E8M0 248-255, whose dots overflow to inf in every form. */
        for (int i = 0; i < NBK * TN_MXFP4_BYTES; i++)
            row[i] = (uint8_t)(unsigned)(rng_float(&r) * 256.0f);
        for (int b = 0; b < NBK; b++) row[b * TN_MXFP4_BYTES] = (uint8_t)(124 + b);
        for (int k = 0; k < NU; k++) {
            for (int i = 0; i < NBK * 32; i++) x[i] = rng_float(&r) * 8.0f - 4.0f;
            tn_quantize_q8_0_act(au[k], x, NBK);
            ap[k] = au[k];
        }
        int multi_same = 1, finite = 1;
        for (int f = 0; f < 2; f++) {
            const int v = f ? vnni : 0;
            for (int n = 1; n <= NU; n++) {
                float got[NU];
                tn_dot_mxfp4_q8_0_multi(row, ap, n, NBK, v, got);
                for (int k = 0; k < n; k++) {
                    const float want = tn_dot_mxfp4_q8_0(row, ap[k], NBK, v);
                    multi_same &= memcmp(&want, &got[k], sizeof(want)) == 0;
                    finite &= isfinite(want) && want != 0.0f;
                }
            }
        }
        TEST_ASSERT(finite, "MXFP4 multi-use dot: the test row's dots are finite and nonzero");
        TEST_ASSERT(multi_same, "MXFP4 multi-use dot: each use's row-dot bits, 1 to 9 uses");
    }

    TnMoEExpertJob ex[GE];
    for (int e = 0; e < GE; e++) {
        TnMoEExpertJob j = { g + (size_t)e * gr * GH, u + (size_t)e * gr * GH, dn + (size_t)e * dr * GD,
                             GGUF_TYPE_MXFP4, GGUF_TYPE_MXFP4, GGUF_TYPE_MXFP4, GH, 1.0f,
                             bg + (size_t)e * GH, bu + (size_t)e * GH, bd + (size_t)e * GD };
        TEST_ASSERT(moe_experts_job_ok(&j, GD), "MXFP4 expert job supported");
        ex[e] = j;
    }
    const int NR = 3, NP = 2;
    float x[3][GD], out[3][GD], ref[3][GD];
    const int pick[3][2] = { { 0, 2 }, { 1, 0 }, { 2, 1 } };
    const float wgt[3][2] = { { 0.7f, 0.3f }, { 0.6f, 0.4f }, { 0.55f, 0.45f } };
    for (int k = 0; k < NR; k++)
        for (int i = 0; i < GD; i++) x[k][i] = rng_float(&r) * 4.0f - 2.0f;
    float *wg = (float *)malloc(sizeof(float) * GD * GH), *wu = (float *)malloc(sizeof(float) * GD * GH);
    float *wd = (float *)malloc(sizeof(float) * GH * GD);
    float maxr = 0.0f, maxd = 0.0f;
    for (int k = 0; k < NR; k++) {
        memset(ref[k], 0, sizeof(ref[k]));
        for (int p = 0; p < NP; p++) {
            const int e = pick[k][p];
            tn_dequant_mxfp4(wg, ex[e].w_gate, (size_t)GD * GH);
            tn_dequant_mxfp4(wu, ex[e].w_up, (size_t)GD * GH);
            tn_dequant_mxfp4(wd, ex[e].w_down, (size_t)GH * GD);
            float h[GH];
            for (int o = 0; o < GH; o++) {
                float a = bg[e * GH + o], b = bu[e * GH + o];
                for (int i = 0; i < GD; i++) { a += wg[o * GD + i] * x[k][i]; b += wu[o * GD + i] * x[k][i]; }
                const float xc = a < 7.0f ? a : 7.0f, yc = b < -7.0f ? -7.0f : b > 7.0f ? 7.0f : b;
                h[o] = xc / (1.0f + expf(-1.702f * xc)) * (yc + 1.0f);
            }
            for (int o = 0; o < GD; o++) {
                float d = bd[e * GD + o];
                for (int i = 0; i < GH; i++) d += wd[o * GH + i] * h[i];
                ref[k][o] += wgt[k][p] * d;
            }
        }
        for (int o = 0; o < GD; o++) maxr = fmaxf(maxr, fabsf(ref[k][o]));
    }
    for (int rows = 1; rows <= NR; rows += NR - 1) {
        memset(out, 0, sizeof(out));
        TnMoERows rr = { &out[0][0], &x[0][0], GD, GD, rows, ex, GE, &pick[0][0], &wgt[0][0], NP };
        TEST_ASSERT(moe_experts_forward_rows(&rr, GD, 3, NULL) == 0, "GPT-OSS experts run");
        for (int k = 0; k < rows; k++)
            for (int o = 0; o < GD; o++) maxd = fmaxf(maxd, fabsf(out[k][o] - ref[k][o]));
    }
    printf("  GPT-OSS experts vs F32 reference: max |diff| %.3g of %.3g\n", (double)maxd, (double)maxr);
    TEST_ASSERT(maxr > 0.0f && maxd <= 0.02f * maxr, "GPT-OSS experts match the reference (activation rounding)");
    /* Each expert has two uses in the 3-row step (the multi-use dots), one
     * when its row runs alone (the row dot): the same bits either way. */
    int alone_same = 1;
    float all[3][GD];
    memset(all, 0, sizeof(all));
    TnMoERows ra = { &all[0][0], &x[0][0], GD, GD, NR, ex, GE, &pick[0][0], &wgt[0][0], NP };
    TEST_ASSERT(moe_experts_forward_rows(&ra, GD, 3, NULL) == 0, "GPT-OSS experts run, 3 rows");
    for (int k = 0; k < NR; k++) {
        float one[GD];
        memset(one, 0, sizeof(one));
        TnMoERows r1 = { one, x[k], GD, GD, 1, ex, GE, pick[k], wgt[k], NP };
        TEST_ASSERT(moe_experts_forward_rows(&r1, GD, 3, NULL) == 0, "GPT-OSS experts run, 1 row");
        alone_same &= memcmp(one, all[k], sizeof(one)) == 0;
    }
    TEST_ASSERT(alone_same, "GPT-OSS experts: each row alone == the same row of a 3-row step");
    free(g); free(u); free(dn); free(bg); free(bu); free(bd); free(wg); free(wu); free(wd);
}

/* The block-exact reference of one MXFP4 row and Q8_0 vector: each block's
 * exact int32 sum, then fmaf((float)sum, e8m0(e) * d, acc) in block order. */
static float mxfp4_be_ref(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        int32_t s = 0;
        for (int j = 0; j < 16; j++)
            s += tn_kvalues_fp4[blk[1 + j] & 15] * a[b].qs[j] +
                 tn_kvalues_fp4[blk[1 + j] >> 4] * a[b].qs[j + 16];
        acc = fmaf((float)s, tn_e8m0_half_to_f32(blk[0]) * a[b].d, acc);
    }
    return acc;
}

static const char *const k_mxfp4_forms[] = { "none", "AVX2", "AVX-512", "AMX" };

/* test_mxfp4_be_experts' checks of what runs where: the units take the
 * CPU's form (be), and the next unit's read-ahead follows its policy. */
static void mxfp4_be_policy_checks(int be) {
    printf("    MXFP4 block-exact units: %s\n", k_mxfp4_forms[be]);
    const char *req = getenv("DAVROS_REQUIRE_AMX");
    TEST_ASSERT(be == TN_MXFP4_BE_AMX || !req || strcmp(req, "1") != 0,
                "DAVROS_REQUIRE_AMX=1: the MXFP4 units run on the tiles");
#if TN_MXFP4_BE_BUILT
    /* The units run on the best form the CPU has, not only beside AMX. */
    const uint32_t isa = tn_isa_cpu(), v2 = TN_ISA_AVX2 | TN_ISA_FMA;
    const uint32_t v512 = v2 | TN_ISA_AVX512F | TN_ISA_AVX512BW | TN_ISA_AVX512VL |
                          TN_ISA_AVX512VNNI;
    const int least = (isa & v512) == v512 ? TN_MXFP4_BE_AVX512
                    : (isa & v2) == v2 ? TN_MXFP4_BE_AVX2 : TN_MXFP4_BE_NONE;
    TEST_ASSERT(be >= least &&
                (be == TN_MXFP4_BE_AMX) == (least == TN_MXFP4_BE_AVX512 && tn_q8_0_amx_ok()),
                "the MXFP4 units take the CPU's form: AVX2 with FMA, AVX-512 VNNI, AMX");
#endif
    TEST_ASSERT(tn_mxfp4_be_next_ok(8, 0) && tn_mxfp4_be_next_ok(31, 0) &&
                !tn_mxfp4_be_next_ok(32, 0) && !tn_mxfp4_be_next_ok(8, 1),
                "the next unit is read ahead below 32 threads, and never on AMD's CPUs");
#if TN_MXFP4_BE_BUILT
    /* Where Linux names the CPU's vendor, the read-ahead's vendor check agrees. */
    FILE *ci = fopen("/proc/cpuinfo", "r");
    if (ci) {
        char ln[256];
        int amd = -1;
        while (amd < 0 && fgets(ln, sizeof(ln), ci))
            if (strncmp(ln, "vendor_id", 9) == 0) amd = strstr(ln, "AuthenticAMD") != NULL;
        fclose(ci);
        TEST_ASSERT(amd < 0 || tn_mxfp4_be_amd() == amd,
                    "tn_mxfp4_be_amd() is /proc/cpuinfo's vendor_id");
    }
#endif
}

/* test_mxfp4_be_experts' check of one form of the unit against the
 * block-exact reference. g holds 32 rows of nbd blocks (gr bytes a row), x
 * n_x rows of nbd * 32 floats. */
static void mxfp4_be_form_check(int form, const uint8_t *g, size_t gr, int nbd, const float *x,
                                int n_x) {
    enum { NV = 65 };
    TnQ8_0ActBlock *a = (TnQ8_0ActBlock *)malloc(sizeof(TnQ8_0ActBlock) * NV * nbd);
    for (int t = 0; t < NV; t++)
        tn_quantize_q8_0_act(a + (size_t)t * nbd, x + (size_t)(t % n_x) * (size_t)(nbd * 32),
                             nbd);
    /* The largest byte products: vectors of all 127 and all -128 against
     * rows of all 12 and all -12 (rows 5 and 6 below). */
    for (int b = 0; b < nbd; b++) {
        memset(a[b].qs, 127, sizeof(a[b].qs));
        memset(a[(size_t)nbd + b].qs, -128, sizeof(a[b].qs));
    }
    void *scratch = tn_aligned_alloc(tn_mxfp4_be_scratch_bytes(nbd), 64);
    float *o = (float *)malloc(sizeof(float) * NV * 16);
    int ok = scratch != NULL && o != NULL;
    static const int ns[] = { 1, 2, 7, 15, 16, 17, 31, 32, 33, 64, 65 };
    const int nbs[] = { 1, 2, 5, nbd };
    uint8_t *wb = (uint8_t *)malloc(32 * gr + 1);
    ok = ok && wb != NULL;
    for (int c = 0; ok && c < 11 * 4 * 2; c++) {
        /* nb blocks of each row and vector (the first nb of nbd), the
         * rows from an even and an odd address, with exponents at both
         * ends of E8M0's range (0 and 1 are its subnormals). */
        const int n = ns[c % 11], nb = nbs[c / 11 % 4];
        const size_t rb = (size_t)nb * TN_MXFP4_BYTES;
        uint8_t *w = wb + c / 44;
        memcpy(w, g, 32 * gr);
        w[0] = 0; w[rb] = 1; w[2 * rb] = 2; w[3 * rb + rb - TN_MXFP4_BYTES] = 200;
        for (int b = 0; b < nb; b++) {
            memset(w + 5 * rb + (size_t)b * TN_MXFP4_BYTES + 1, 0x77, 16);
            memset(w + 6 * rb + (size_t)b * TN_MXFP4_BYTES + 1, 0xFF, 16);
        }
        if (form == TN_MXFP4_BE_AMX && n >= 16) tn_q8_0_amx_begin();
        tn_mxfp4_be_unit(form, w, rb, nb, a, (size_t)nbd * sizeof(TnQ8_0ActBlock), n, o, 16,
                         w + 16 * rb, scratch);
        if (form == TN_MXFP4_BE_AMX && n >= 16) tn_q8_0_amx_end();
        for (int t = 0; t < n; t++)
            for (int k = 0; k < 16; k++) {
                const float ref = mxfp4_be_ref(w + (size_t)k * rb, a + (size_t)t * nbd, nb);
                if (o[t * 16 + k] == ref) continue;
                if (ok) printf("    %s: %d vectors, %d blocks, offset %d: vector %d row "
                               "%d differs\n", k_mxfp4_forms[form], n, nb, c / 44, t, k);
                ok = 0;
            }
    }
    free(wb);
    char msg[96];
    snprintf(msg, sizeof(msg), "MXFP4 unit (%s) == the block-exact reference", k_mxfp4_forms[form]);
    TEST_ASSERT(ok, msg);
    tn_aligned_free(scratch);
    free(o);
    free(a);
}

/* MXFP4 experts on the block-exact units (math/mxfp4_amx.h, rows 5-298 and
 * 5-320), where tn_mxfp4_be_ok(): every form this CPU has (AVX2, AVX-512,
 * AMX) equals the block-exact reference at vector counts on both sides of
 * each form's switches (the in-register form below 16, groups of 16 and
 * their tails), at four block counts, from unaligned rows and with the
 * largest byte products; and through the executor every row of 15-, 16-,
 * 17- and 64-row steps equals that row alone, with and without a pool.
 * Elsewhere the executor's rows hold to the same check on the row dots. */
static void test_mxfp4_be_experts(void) {
    enum { MD = 512, MH = 256, ME = 4, MP = 2, MR = 64 };
    unsigned long long r; rng_seed(&r, 5298);
    const int nbd = MD / 32, nbh = MH / 32;
    const size_t gr = (size_t)nbd * TN_MXFP4_BYTES, dr = (size_t)nbh * TN_MXFP4_BYTES;
    uint8_t *g = (uint8_t *)malloc(gr * MH * ME), *u = (uint8_t *)malloc(gr * MH * ME);
    uint8_t *dn = (uint8_t *)malloc(dr * MD * ME);
    for (size_t i = 0; i < gr * MH * ME; i++) {
        const int e = i % TN_MXFP4_BYTES == 0;   /* an exponent byte: 2^-5 .. 2^-2 */
        g[i] = (uint8_t)(e ? 123 + (unsigned)(rng_float(&r) * 4.0f) : rng_float(&r) * 256.0f);
        u[i] = (uint8_t)(e ? 123 + (unsigned)(rng_float(&r) * 4.0f) : rng_float(&r) * 256.0f);
    }
    for (size_t i = 0; i < dr * MD * ME; i++)
        dn[i] = i % TN_MXFP4_BYTES == 0 ? (uint8_t)(122 + (unsigned)(rng_float(&r) * 4.0f))
                                        : (uint8_t)(rng_float(&r) * 256.0f);
    static float x[MR][MD], out[MR][MD], alone[MR][MD];
    for (int k = 0; k < MR; k++)
        for (int i = 0; i < MD; i++) x[k][i] = rng_float(&r) * 2.0f - 1.0f;
    const int be = tn_mxfp4_be_ok();
    mxfp4_be_policy_checks(be);
    for (int form = TN_MXFP4_BE_AVX2; form <= be; form++)
        mxfp4_be_form_check(form, g, gr, nbd, &x[0][0], MR);
    TnMoEExpertJob ex[ME];
    for (int e = 0; e < ME; e++) {
        const TnMoEExpertJob j = { g + (size_t)e * gr * MH, u + (size_t)e * gr * MH,
                                   dn + (size_t)e * dr * MD, GGUF_TYPE_MXFP4, GGUF_TYPE_MXFP4,
                                   GGUF_TYPE_MXFP4, MH, 1.0f, NULL, NULL, NULL };
        ex[e] = j;
    }
    int pick[MR][MP];
    float wgt[MR][MP];
    for (int k = 0; k < MR; k++) {
        pick[k][0] = 0; pick[k][1] = 1 + k % (ME - 1);   /* expert 0: the step's row count */
        wgt[k][0] = 0.6f; wgt[k][1] = 0.4f;
    }
    ThreadPool *tp = threadpool_create(3);
    int ok = 1;
    for (int k = 0; k < MR; k++) {
        memset(alone[k], 0, sizeof(alone[k]));
        TnMoERows r1 = { alone[k], x[k], MD, MD, 1, ex, ME, pick[k], wgt[k], MP };
        ok &= moe_experts_forward_rows(&r1, MD, 3, NULL) == 0;
    }
    static const int rs[] = { 15, 16, 17, 64 };
    for (int c = 0; c < 5; c++) {
        const int n = c < 4 ? rs[c] : MR;
        memset(out, 0, sizeof(out));
        TnMoERows rn = { &out[0][0], &x[0][0], MD, MD, n, ex, ME, &pick[0][0], &wgt[0][0], MP };
        ok &= moe_experts_forward_rows(&rn, MD, 3, c < 4 ? tp : NULL) == 0;
        for (int k = 0; k < n; k++)
            if (memcmp(out[k], alone[k], sizeof(out[k])) != 0) {
                printf("    %d rows%s: row %d differs from row %d alone\n", n,
                       c < 4 ? "" : " (no pool)", k, k);
                ok = 0;
                break;
            }
    }
    TEST_ASSERT(ok, "MXFP4 experts: each row alone == that row in 15-, 16-, 17- and 64-row steps, "
                    "with and without a pool (bits)");
    threadpool_destroy(tp);
    free(g); free(u); free(dn);
}

static void test_ffn_rows_match_single(void) {
    unsigned long long r; rng_seed(&r, 316);
    ThreadPool *tp = threadpool_create(3);
    for (int c = 0; c < 6; c++) {
        const int with_shared = c & 1, kind = c >> 1;
        RowsModel m;
        rows_model_build(&m, with_shared, kind, &r);
        /* 40 rows: a prompt step's routing runs on the pool from 16. */
        static const int ns[] = { 1, 2, 5, 16, 40 };
        int ok = 1, distinct = 0;
        for (size_t i = 0; i < sizeof ns / sizeof *ns; i++) {
            int same = 0;
            int d = check_rows(&m, ns[i], tp, &r, &same);
            if (ns[i] == 16) distinct = d;
            ok &= same;
            same = 0;
            check_rows(&m, ns[i], NULL, &r, &same);   /* no pool */
            ok &= same;
        }
        static const char *const what[6] = {
            "rows at once == each row alone (Q4_K/Q5_0 routed experts)",
            "rows at once == each row alone (Q4_K/Q5_0 routed + Q4_K shared expert)",
            "rows at once == each row alone (Q8_0 routed experts, GEMM path)",
            "rows at once == each row alone (Q8_0 routed + Q4_K shared expert)",
            "rows at once == each row alone (Q4_K/Q6_K routed experts)",
            "rows at once == each row alone (Q4_K/Q6_K routed + Q4_K shared expert)",
        };
        TEST_ASSERT(distinct > TOPK, "the 16 rows pick different experts");
        TEST_ASSERT(ok, what[c]);
        rows_model_free(&m);
    }
    threadpool_destroy(tp);
}

static void test_router_opts(void) {
    enum { D = 8, E = 6, K = 2 };
    float gw[E * D], x[D];
    unsigned long long r; rng_seed(&r, 31);
    for (int i = 0; i < E * D; i++) gw[i] = rng_float(&r) * 2.0f - 1.0f;
    for (int i = 0; i < D; i++) x[i] = rng_float(&r) * 2.0f - 1.0f;
    float logits[E];
    for (int e = 0; e < E; e++) { logits[e] = 0; for (int i = 0; i < D; i++) logits[e] += gw[e * D + i] * x[i]; }

    float sc[E]; int sel[K]; float w0[K], w1[K], w2[K], w3[K];
    moe_router_forward(sc, sel, w0, x, gw, D, E, K, NULL);
    int sel0[K]; memcpy(sel0, sel, sizeof(sel));
    double z = 0; float mx = logits[0];
    for (int e = 1; e < E; e++) if (logits[e] > mx) mx = logits[e];
    for (int e = 0; e < E; e++) z += exp((double)logits[e] - mx);
    TEST_ASSERT(fabs(w0[0] - exp((double)logits[sel[0]] - mx) / z) < 1e-5, "default = raw softmax probability");
    TEST_ASSERT(w0[0] >= w0[1], "top-k in descending order");

    MoERouterOpts on = { MOE_GATING_SOFTMAX, 1, 0.0f, NULL, NULL, 0, 0 };
    moe_router_forward_opts(sc, sel, w1, x, gw, D, E, K, &on, NULL);
    TEST_ASSERT(sel[0] == sel0[0] && sel[1] == sel0[1], "norm does not change selection");
    TEST_ASSERT(fabsf(w1[0] + w1[1] - 1.0f) < 1e-6f, "norm: selected weights sum to 1");
    TEST_ASSERT(fabsf(w1[0] / w1[1] - w0[0] / w0[1]) < 1e-4f, "norm keeps ratios");

    MoERouterOpts scl = { MOE_GATING_SOFTMAX, 0, 16.0f, NULL, NULL, 0, 0 };
    moe_router_forward_opts(sc, sel, w2, x, gw, D, E, K, &scl, NULL);
    TEST_ASSERT(fabsf(w2[0] - 16.0f * w0[0]) < 1e-5f, "scale multiplies the weights");

    MoERouterOpts sig = { MOE_GATING_SIGMOID, 0, 0.0f, NULL, NULL, 0, 0 };
    moe_router_forward_opts(sc, sel, w3, x, gw, D, E, K, &sig, NULL);
    TEST_ASSERT(sel[0] == sel0[0], "sigmoid is monotone: same top-1");
    TEST_ASSERT(fabsf(w3[0] - 1.0f / (1.0f + expf(-logits[sel[0]]))) < 1e-5f, "sigmoid gating weight");

    /* A selection bias picks the expert least likely without it, and its
     * weight stays its unbiased probability (Nemotron-H exp_probs_b). */
    int worst = 0;
    for (int e = 1; e < E; e++) if (logits[e] < logits[worst]) worst = e;
    float bias[E] = { 0 };
    bias[worst] = 100.0f;
    MoERouterOpts sb = { MOE_GATING_SIGMOID, 0, 0.0f, bias, NULL, 0, 0 };
    float w4[K];
    moe_router_forward_opts(sc, sel, w4, x, gw, D, E, K, &sb, NULL);
    TEST_ASSERT(sel[0] == worst, "selection bias steers the top-k choice");
    TEST_ASSERT(fabsf(w4[0] - 1.0f / (1.0f + expf(-logits[worst]))) < 1e-5f,
                "selection bias does not enter the weight");
}

/* rows x n weights of IQ4_XS (bb 136, 256 a block), IQ1_S (bb 50, 256),
 * TQ1_0 (bb 54, 256, d last), IQ3_XXS (bb 98, 256), IQ1_M (bb 56, 256, d in
 * the top nibbles of the last four u16s) or IQ4_NL (bb 18, 32) as random
 * indices and scales, an f16 d small enough that a 512-wide dot stays near 1
 * (there is no IQ quantizer here). */
static void make_iq4(uint8_t *w, int rows, int n, size_t bb, int per, unsigned long long *r) {
    const size_t d_at = bb == 54 ? 52 : 0;
    const size_t bytes = (size_t)rows * (size_t)(n / per) * bb;
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t)(rng_float(r) * 256.0f);
    for (size_t b = 0; b < bytes / bb; b++) {
        const uint16_t d = (uint16_t)(per == 256 ? 0x0C00 + (uint16_t)(rng_float(r) * 512.0f)
                                                 : 0x1C00 + (uint16_t)(rng_float(r) * 512.0f));
        if (bb == 56) {
            uint16_t sc[4];
            memcpy(sc, w + b * bb + 48, 8);
            for (int k = 0; k < 4; k++)
                sc[k] = (uint16_t)((sc[k] & 0x0FFFu) | (((d >> (4 * k)) & 0xFu) << 12));
            memcpy(w + b * bb + 48, sc, 8);
        } else {
            memcpy(w + b * bb + d_at, &d, 2);
        }
    }
}

/* Q5_K, Q3_K, Q2_K, IQ4_XS, IQ4_NL, IQ1_S, TQ1_0, IQ3_XXS and IQ1_M experts: three of one type
 * (gate, up and down), the K-quants quantized from random floats by
 * quant/kquant.h, the IQ4 types random blocks (make_iq4), two picks a
 * row. Against the F32 reference of the dequantized weights, and n rows at
 * once against each row alone. */
/* x8-repacked Q4_K experts (TN_MOE_TYPE_Q4K_X8, row 5-255): row 0's output
 * alone in a step equals its output inside 2-, 8- and 64-row steps, bit for
 * bit, so a row's result does not depend on the batch (3.18), whichever x8
 * kernel the use count picks (one use: the AVX2 GEMM; 4-15: the AVX-512
 * VNNI unit; 16+: AMX tiles, where the host has them); the rows' outputs
 * match the GGUF-rows experts within the rounding of a different kernel.
 * With q6, expert 0's down matrix is Q6_K GGUF rows (Qwen3-Coder's mix,
 * row 5-299): every row of 15-, 16-, 17- and 64-row steps equals that row
 * alone, as expert 0's down dots cross from the multi dot to the AMX tile
 * unit at 16 uses; the tile unit runs from 16 uses only; and the 64-row
 * step's down pass runs both tile kernels (the other experts' x8 downs
 * have 16+ uses there). */
static void x8_experts_case(int q6) {
    enum { XD = 512, XH = 256, XE = 4, XP = 2, XR = 64 };
    unsigned long long r; rng_seed(&r, q6 ? 5299 : 5255);
    const int nbd = XD / 256, nbh = XH / 256;
    const size_t gr = (size_t)nbd * 144, dr = (size_t)nbh * 144, dr6 = (size_t)nbh * TN_Q6K_BYTES;
    uint8_t *g = (uint8_t *)malloc(gr * XH * XE), *u = (uint8_t *)malloc(gr * XH * XE);
    uint8_t *dn = (uint8_t *)malloc(dr * XD * XE), *dn6 = (uint8_t *)malloc(dr6 * XD);
    for (int i = 0; i < XH * XE * nbd; i++) {
        fill_q4k(g + (size_t)i * 144, &r);
        fill_q4k(u + (size_t)i * 144, &r);
    }
    for (int i = 0; i < XD * XE * nbh; i++) fill_q4k(dn + (size_t)i * 144, &r);
    for (int i = 0; i < XD * nbh; i++) fill_q6k(dn6 + (size_t)i * TN_Q6K_BYTES, &r);
    /* The x8 copies, expert after expert, as the loader makes them. */
    const size_t gx = (size_t)(XH / 8) * nbd * sizeof(TnQ4KX8Block);
    const size_t dx = (size_t)(XD / 8) * nbh * sizeof(TnQ4KX8Block);
    uint8_t *g8 = (uint8_t *)malloc(gx * XE), *u8 = (uint8_t *)malloc(gx * XE);
    uint8_t *d8 = (uint8_t *)malloc(dx * XE);
    for (int e = 0; e < XE; e++) {
        for (int k = 0; k < XH / 8; k++) {
            const uint8_t *rg[8], *ru[8];
            for (int i = 0; i < 8; i++) {
                rg[i] = g + ((size_t)e * XH + (size_t)k * 8 + i) * gr;
                ru[i] = u + ((size_t)e * XH + (size_t)k * 8 + i) * gr;
            }
            tn_q4k_repack_x8((TnQ4KX8Block *)(g8 + e * gx) + (size_t)k * nbd, rg, nbd);
            tn_q4k_repack_x8((TnQ4KX8Block *)(u8 + e * gx) + (size_t)k * nbd, ru, nbd);
        }
        for (int k = 0; k < XD / 8; k++) {
            const uint8_t *rd[8];
            for (int i = 0; i < 8; i++) rd[i] = dn + ((size_t)e * XD + (size_t)k * 8 + i) * dr;
            tn_q4k_repack_x8((TnQ4KX8Block *)(d8 + e * dx) + (size_t)k * nbh, rd, nbh);
        }
    }
    TnMoEExpertJob ex[XE], ref[XE];
    for (int e = 0; e < XE; e++) {
        const TnMoEExpertJob j = { g8 + e * gx, u8 + e * gx, d8 + e * dx, TN_MOE_TYPE_Q4K_X8,
                                   TN_MOE_TYPE_Q4K_X8, TN_MOE_TYPE_Q4K_X8, XH, 1.0f,
                                   NULL, NULL, NULL };
        const TnMoEExpertJob k = { g + e * gr * XH, u + e * gr * XH, dn + e * dr * XD,
                                   GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K, XH, 1.0f,
                                   NULL, NULL, NULL };
        ex[e] = j;
        ref[e] = k;
    }
    if (q6) {
        ex[0].w_down = ref[0].w_down = dn6;
        ex[0].down_type = ref[0].down_type = GGUF_TYPE_Q6_K;
    }
    TEST_ASSERT(moe_experts_job_ok(&ex[0], XD), "x8 expert jobs supported");
    static float x[XR][XD], out[XR][XD], alone[XR][XD], rows[XR][XD];
    int pick[XR][XP];
    float wgt[XR][XP];
    for (int k = 0; k < XR; k++) {
        for (int i = 0; i < XD; i++) x[k][i] = rng_float(&r) * 2.0f - 1.0f;
        /* Expert 0 in every row: its use count is the step's row count. */
        pick[k][0] = 0; pick[k][1] = 1 + k % (XE - 1);
        wgt[k][0] = 0.6f; wgt[k][1] = 0.4f;
    }
    ThreadPool *tp = threadpool_create(3);
    int ok = 1;
    memset(alone, 0, sizeof(alone));
    for (int k = 0; k < (q6 ? XR : 1); k++) {
        TnMoERows r1 = { alone[k], x[k], XD, XD, 1, ex, XE, pick[k], wgt[k], XP };
        ok &= moe_experts_forward_rows(&r1, XD, 0, tp) == 0;
    }
    static const int ns_x8[] = { 2, 8, 64 }, ns_q6[] = { 15, 16, 17, 64 };
    const int *ns = q6 ? ns_q6 : ns_x8, n_ns = q6 ? 4 : 3;
    int tiles_ok = 1;
    for (int c = 0; c < n_ns; c++) {
        memset(out, 0, sizeof(out));
        TnMoERows rn = { &out[0][0], &x[0][0], XD, XD, ns[c], ex, XE, &pick[0][0], &wgt[0][0],
                         XP };
        const long long t0 = moe_experts_q6k_tile_passes();
        ok &= moe_experts_forward_rows(&rn, XD, 0, tp) == 0;
        const int tiled = moe_experts_q6k_tile_passes() > t0;
        if (q6) tiles_ok &= tiled == (tn_q8_0_amx_ok() && ns[c] >= 16);
        for (int k = 0; k < (q6 ? ns[c] : 1); k++)
            if (memcmp(out[k], alone[k], sizeof(alone[k])) != 0) {
                printf("    %d rows: row %d differs from row %d alone\n", ns[c], k, k);
                ok = 0;
                break;
            }
    }
    if (q6) {
        TEST_ASSERT(ok, "x8 gate/up, Q6_K down: each row alone == that row in 15-, 16-, 17- and "
                        "64-row steps (bits)");
        printf("    Q6_K down tile unit (AMX): %s\n", tn_q8_0_amx_ok() ? "yes" : "no");
        TEST_ASSERT(tiles_ok, "Q6_K down: the AMX tile unit runs from 16 uses, never below or "
                              "without AMX");
        const char *req = getenv("DAVROS_REQUIRE_AMX");
        TEST_ASSERT(tn_q8_0_amx_ok() || !req || strcmp(req, "1") != 0,
                    "DAVROS_REQUIRE_AMX=1: the AMX tiles are in use");
    } else {
        TEST_ASSERT(ok, "x8 experts: a row alone == that row in 2-, 8- and 64-row steps (bits)");
    }
    /* The same experts as GGUF rows, on the row dots: the x8 form's bits,
     * one row (the single dots) and 64 (the multi dots). Which form a load
     * keeps (its room for the copies, --expert-stream) must not show. */
    static const int ns_rows[] = { 1, XR };
    int same = 1;
    for (int c = 0; c < 2; c++) {
        const int n = ns_rows[c];
        memset(out, 0, sizeof(out));
        memset(rows, 0, sizeof(rows));
        TnMoERows rx = { &out[0][0], &x[0][0], XD, XD, n, ex, XE, &pick[0][0], &wgt[0][0], XP };
        TnMoERows rk = { &rows[0][0], &x[0][0], XD, XD, n, ref, XE, &pick[0][0], &wgt[0][0], XP };
        same &= moe_experts_forward_rows(&rx, XD, 0, tp) == 0 &&
                moe_experts_forward_rows(&rk, XD, 0, tp) == 0 &&
                memcmp(out, rows, sizeof(float) * (size_t)n * XD) == 0;
    }
    TEST_ASSERT(same, "x8 experts == GGUF-rows experts, 1 row and 64 (bits)");
    threadpool_destroy(tp);
    free(g); free(u); free(dn); free(dn6); free(g8); free(u8); free(d8);
}

static void test_x8_experts(void) {
    if (!tn_q4k_x8_has_simd()) { printf("    (no x8 kernels on this host) skipped\n"); return; }
    x8_experts_case(0);
    x8_experts_case(1);
}

static void test_kq_experts(void) {
    enum { KD = 512, KH = 256, KE = 3, KR = 4, KP = 2, NT = 9 };
    static const int types[NT] = { GGUF_TYPE_Q5_K, GGUF_TYPE_Q3_K, GGUF_TYPE_Q2_K,
                                   GGUF_TYPE_IQ4_XS, GGUF_TYPE_IQ4_NL, GGUF_TYPE_IQ1_S,
                                   GGUF_TYPE_TQ1_0, GGUF_TYPE_IQ3_XXS, GGUF_TYPE_IQ1_M };
    unsigned long long r; rng_seed(&r, 4141);
    float *wf = (float *)malloc(sizeof(float) * KD * KH * KE * 3);
    float *wd = (float *)malloc(sizeof(float) * KD * KH * KE * 3);
    for (int t = 0; t < NT; t++) {
        const int ty = types[t];
        const int iq = ty == GGUF_TYPE_IQ4_XS || ty == GGUF_TYPE_IQ4_NL || ty == GGUF_TYPE_IQ1_S ||
                       ty == GGUF_TYPE_TQ1_0 || ty == GGUF_TYPE_IQ3_XXS || ty == GGUF_TYPE_IQ1_M;
        const int per = ty == GGUF_TYPE_IQ4_NL ? 32 : 256;
        const size_t bb = ty == GGUF_TYPE_IQ4_XS ? 136 : ty == GGUF_TYPE_IQ1_S ? 50 :
                          ty == GGUF_TYPE_TQ1_0  ? 54  : ty == GGUF_TYPE_IQ3_XXS ? 98 :
                          ty == GGUF_TYPE_IQ1_M  ? 56  : 18;
        const size_t gr = iq ? (size_t)KD / per * bb : kq_row_size(ty, KD);
        const size_t dr = iq ? (size_t)KH / per * bb : kq_row_size(ty, KH);
        uint8_t *g = (uint8_t *)malloc(gr * KH * KE), *u = (uint8_t *)malloc(gr * KH * KE);
        uint8_t *dn = (uint8_t *)malloc(dr * KD * KE);
        for (int i = 0; i < KD * KH * KE * 3; i++) wf[i] = (rng_float(&r) * 2.0f - 1.0f) * 0.06f;
        const size_t ne = (size_t)KD * KH * KE;
        if (iq) {
            make_iq4(g, KH * KE, KD, bb, per, &r);
            make_iq4(u, KH * KE, KD, bb, per, &r);
            make_iq4(dn, KD * KE, KH, bb, per, &r);
        } else {
            kq_quantize_rows(ty, wf, g, (int64_t)KH * KE, KD, NULL);
            kq_quantize_rows(ty, wf + ne, u, (int64_t)KH * KE, KD, NULL);
            kq_quantize_rows(ty, wf + 2 * ne, dn, (int64_t)KD * KE, KH, NULL);
        }
        gguf_dequant(wd, g, ty, ne);
        gguf_dequant(wd + ne, u, ty, ne);
        gguf_dequant(wd + 2 * ne, dn, ty, ne);
        TnMoEExpertJob ex[KE];
        int ok = 1;
        for (int e = 0; e < KE; e++) {
            TnMoEExpertJob j = { g + (size_t)e * gr * KH, u + (size_t)e * gr * KH,
                                 dn + (size_t)e * dr * KD, ty, ty, ty, KH, 1.0f, NULL, NULL, NULL };
            ok &= moe_experts_job_ok(&j, KD);
            ex[e] = j;
        }
        TEST_ASSERT(ok, "Q5_K .. IQ1_S, TQ1_0 expert jobs supported");
        static float x[KR][KD], out[KR][KD], one[KD], ref[KD];
        const int pick[KR][KP] = { { 0, 2 }, { 1, 0 }, { 2, 1 }, { 0, 1 } };
        const float wgt[KR][KP] = { { 0.7f, 0.3f }, { 0.6f, 0.4f }, { 0.55f, 0.45f }, { 0.5f, 0.5f } };
        for (int k = 0; k < KR; k++)
            for (int i = 0; i < KD; i++) x[k][i] = rng_float(&r) * 2.0f - 1.0f;
        memset(out, 0, sizeof(out));
        TnMoERows rr = { &out[0][0], &x[0][0], KD, KD, KR, ex, KE, &pick[0][0], &wgt[0][0], KP };
        TEST_ASSERT(moe_experts_forward_rows(&rr, KD, 0, NULL) == 0, "K-quant experts run");
        float maxd = 0.0f, maxr = 0.0f;
        int same = 1;
        for (int k = 0; k < KR; k++) {
            memset(one, 0, sizeof(one));
            TnMoERows r1 = { one, x[k], KD, KD, 1, ex, KE, pick[k], wgt[k], KP };
            same &= moe_experts_forward_rows(&r1, KD, 0, NULL) == 0 &&
                    memcmp(one, out[k], sizeof(one)) == 0;
            memset(ref, 0, sizeof(ref));
            for (int p = 0; p < KP; p++) {
                const int e = pick[k][p];
                const float *wg = wd + (size_t)e * KH * KD, *wu = wg + ne;
                const float *wn = wd + 2 * ne + (size_t)e * KD * KH;
                float h[KH];
                for (int o = 0; o < KH; o++) {
                    float a = 0.0f, b = 0.0f;
                    for (int i = 0; i < KD; i++) { a += wg[o * KD + i] * x[k][i]; b += wu[o * KD + i] * x[k][i]; }
                    h[o] = a / (1.0f + expf(-a)) * b;
                }
                for (int o = 0; o < KD; o++) {
                    float d = 0.0f;
                    for (int i = 0; i < KH; i++) d += wn[o * KH + i] * h[i];
                    ref[o] += wgt[k][p] * d;
                }
            }
            for (int o = 0; o < KD; o++) {
                maxr = fmaxf(maxr, fabsf(ref[o]));
                maxd = fmaxf(maxd, fabsf(out[k][o] - ref[o]));
            }
        }
        printf("  %s experts vs F32 reference: max |diff| %.3g of %.3g\n", gguf_type_name(ty),
               (double)maxd, (double)maxr);
        TEST_ASSERT(maxr > 0.0f && maxd <= 0.03f * maxr, "K-quant experts match the reference");
        TEST_ASSERT(same, "K-quant experts: rows at once == each row alone (bits)");
        free(g); free(u); free(dn);
    }
    free(wf); free(wd);
}

/* The imatrix hook's record of one call: which weight, and the sum of its
 * input (enough to tell inputs apart). */
#define HOOK_MAX 64
static struct { const tn_i8 *w; int n; double sum; } g_hook[HOOK_MAX];
static int g_n_hook;
static void record_hook(const tn_i8 *w, const float *x, int n, int n_tokens) {
    if (g_n_hook >= HOOK_MAX || n_tokens != 1) { g_n_hook = HOOK_MAX + 1; return; }
    double s = 0;
    for (int j = 0; j < n; j++) s += x[j];
    g_hook[g_n_hook].w = w; g_hook[g_n_hook].n = n; g_hook[g_n_hook].sum = s;
    g_n_hook++;
}

static uint16_t f32_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }

/* Float experts (F32, F16, BF16): the fused executor against the F32
 * reference, and the imatrix hook's view of the uses. */
static void test_float_experts(void) {
    enum { FD = 64, FH = 48, FE = 3, FR = 3, FP = 2 };
    static const int types[3] = { GGUF_TYPE_F32, GGUF_TYPE_F16, GGUF_TYPE_BF16 };
    unsigned long long r; rng_seed(&r, 5151);
    const size_t ne = (size_t)FD * FH * FE;
    float *wf = (float *)malloc(sizeof(float) * ne * 3), *wd = (float *)malloc(sizeof(float) * ne * 3);
    uint8_t *raw = (uint8_t *)malloc(sizeof(float) * ne * 3);
    for (int t = 0; t < 3; t++) {
        const int ty = types[t], eb = ty == GGUF_TYPE_F32 ? 4 : 2;
        for (size_t i = 0; i < ne * 3; i++) {
            wf[i] = (rng_float(&r) * 2.0f - 1.0f) * 0.2f;
            if (ty == GGUF_TYPE_F32) memcpy(raw + i * 4, &wf[i], 4);
            else {
                uint16_t h = ty == GGUF_TYPE_F16 ? f32_to_fp16(wf[i]) : f32_to_bf16(wf[i]);
                memcpy(raw + i * 2, &h, 2);
                wd[i] = ty == GGUF_TYPE_F16 ? fp16_to_f32(h) : 0.0f;
                if (ty == GGUF_TYPE_BF16) { uint32_t u = (uint32_t)h << 16; memcpy(&wd[i], &u, 4); }
            }
            if (ty == GGUF_TYPE_F32) wd[i] = wf[i];
        }
        const uint8_t *g = raw, *u = raw + ne * eb, *dn = raw + 2 * ne * eb;
        TnMoEExpertJob ex[FE];
        for (int e = 0; e < FE; e++) {
            TnMoEExpertJob j = { g + (size_t)e * FH * FD * eb, u + (size_t)e * FH * FD * eb,
                                 dn + (size_t)e * FD * FH * eb, ty, ty, ty, FH, 1.0f, NULL, NULL, NULL };
            ex[e] = j;
        }
        TEST_ASSERT(moe_experts_job_ok(&ex[0], FD), "float expert jobs supported");
        static float x[FR][FD], out[FR][FD], h[FR][FP][FH];
        const int pick[FR][FP] = { { 0, 2 }, { 1, 0 }, { 2, 1 } };
        const float wgt[FR][FP] = { { 0.7f, 0.3f }, { 0.6f, 0.4f }, { 0.55f, 0.45f } };
        for (int k = 0; k < FR; k++)
            for (int i = 0; i < FD; i++) x[k][i] = rng_float(&r) * 2.0f - 1.0f;
        memset(out, 0, sizeof(out));
        g_n_hook = 0;
        tn_imatrix_hook = record_hook;
        TnMoERows rr = { &out[0][0], &x[0][0], FD, FD, FR, ex, FE, &pick[0][0], &wgt[0][0], FP };
        TEST_ASSERT(moe_experts_forward_rows(&rr, FD, 0, NULL) == 0, "float experts run");
        tn_imatrix_hook = NULL;
        float maxd = 0.0f, maxr = 0.0f;
        for (int k = 0; k < FR; k++) {
            float ref[FD] = { 0 };
            for (int p = 0; p < FP; p++) {
                const int e = pick[k][p];
                const float *wg = wd + (size_t)e * FH * FD, *wu = wg + ne, *wn = wd + 2 * ne + (size_t)e * FD * FH;
                for (int o = 0; o < FH; o++) {
                    float a = 0.0f, b = 0.0f;
                    for (int i = 0; i < FD; i++) { a += wg[o * FD + i] * x[k][i]; b += wu[o * FD + i] * x[k][i]; }
                    h[k][p][o] = a / (1.0f + expf(-a)) * b;
                }
                for (int o = 0; o < FD; o++) {
                    float d = 0.0f;
                    for (int i = 0; i < FH; i++) d += wn[o * FH + i] * h[k][p][i];
                    ref[o] += wgt[k][p] * d;
                }
            }
            for (int o = 0; o < FD; o++) {
                maxr = fmaxf(maxr, fabsf(ref[o]));
                maxd = fmaxf(maxd, fabsf(out[k][o] - ref[o]));
            }
        }
        printf("  %s experts vs F32 reference: max |diff| %.3g of %.3g\n", gguf_type_name(ty),
               (double)maxd, (double)maxr);
        TEST_ASSERT(maxr > 0.0f && maxd <= 1e-3f * maxr, "float experts match the reference");
        /* Three calls a use (gate, up, down), each use once, with its input. */
        int seen_ok = g_n_hook == FR * FP * 3;
        for (int k = 0; seen_ok && k < FR; k++)
            for (int p = 0; p < FP; p++) {
                const TnMoEExpertJob *jb = &ex[pick[k][p]];
                double xs = 0, hs = 0;
                for (int i = 0; i < FD; i++) xs += x[k][i];
                for (int i = 0; i < FH; i++) hs += h[k][p][i];
                int got_g = 0, got_u = 0, got_d = 0;
                for (int c = 0; c < g_n_hook; c++) {
                    got_g += g_hook[c].w == (const tn_i8 *)jb->w_gate && g_hook[c].n == FD && fabs(g_hook[c].sum - xs) < 1e-4;
                    got_u += g_hook[c].w == (const tn_i8 *)jb->w_up && g_hook[c].n == FD && fabs(g_hook[c].sum - xs) < 1e-4;
                    got_d += g_hook[c].w == (const tn_i8 *)jb->w_down && g_hook[c].n == FH && fabs(g_hook[c].sum - hs) < 1e-3 * (1 + fabs(hs));
                }
                seen_ok &= got_g == 1 && got_u == 1 && got_d == 1;
            }
        TEST_ASSERT(seen_ok, "the imatrix hook sees each use's gate/up input and down input once");
    }
    free(wf); free(wd); free(raw);
}

/* Q8_0 experts under tn_q8_0_f32_activations (row 1-85): the executor runs
 * them on the F32 activations with the bits of F32 copies of the same
 * weights (gguf_dequant), at one row and at rows enough that an expert
 * gets the uses that would make it a Q8_0 GEMM; with the switch off it
 * still rounds them to 8 bits (the outputs differ). */
static void test_q8_0_f32_experts(void) {
    enum { QD = 256, QH = 64, QE = 3, QR = 6, QP = 2 };
    unsigned long long r; rng_seed(&r, 8585);
    const size_t ne = (size_t)QD * QH, nb = ne / 32;
    uint8_t *q = (uint8_t *)malloc(nb * 34 * 3 * QE);
    float *f = (float *)malloc(sizeof(float) * ne * 3 * QE);
    for (size_t i = 0; i < nb * 3 * QE; i++) fill_legacy(q + i * 34, GGUF_TYPE_Q8_0, &r);
    TEST_ASSERT(gguf_dequant(f, q, GGUF_TYPE_Q8_0, ne * 3 * QE) == 0, "the F32 copies");
    TnMoEExpertJob jq[QE], jf[QE];
    for (int e = 0; e < QE; e++) {
        const size_t g = (size_t)e * 3, u = g + 1, d = g + 2;
        TnMoEExpertJob a = { q + g * nb * 34, q + u * nb * 34, q + d * nb * 34, GGUF_TYPE_Q8_0,
                             GGUF_TYPE_Q8_0, GGUF_TYPE_Q8_0, QH, 1.0f, NULL, NULL, NULL };
        TnMoEExpertJob b = { (const uint8_t *)(f + g * ne), (const uint8_t *)(f + u * ne),
                             (const uint8_t *)(f + d * ne), GGUF_TYPE_F32, GGUF_TYPE_F32,
                             GGUF_TYPE_F32, QH, 1.0f, NULL, NULL, NULL };
        jq[e] = a;
        jf[e] = b;
    }
    static float x[QR][QD], oq[QR][QD], of[QR][QD], o8[QR][QD];
    int pick[QR][QP];
    float wgt[QR][QP];
    for (int k = 0; k < QR; k++) {
        for (int i = 0; i < QD; i++) x[k][i] = rng_float(&r) * 2.0f - 1.0f;
        pick[k][0] = 0;   /* expert 0 in every row: QR uses, a GEMM with 8-bit activations */
        pick[k][1] = 1 + k % 2;
        wgt[k][0] = 0.6f;
        wgt[k][1] = 0.4f;
    }
    ThreadPool *tp = threadpool_create(3);
    for (int n = 1; n <= QR; n += QR - 1) {
        TnMoERows rq = { &oq[0][0], &x[0][0], QD, QD, n, jq, QE, &pick[0][0], &wgt[0][0], QP };
        TnMoERows rf = rq, r8 = rq;
        rf.out = &of[0][0];
        rf.experts = jf;
        r8.out = &o8[0][0];
        memset(oq, 0, sizeof(oq));
        memset(of, 0, sizeof(of));
        memset(o8, 0, sizeof(o8));
        tn_q8_0_f32_activations = 1;
        int ok = moe_experts_forward_rows(&rq, QD, 0, tp) == 0 &&
                 moe_experts_forward_rows(&rf, QD, 0, tp) == 0;
        tn_q8_0_f32_activations = 0;
        ok = ok && moe_experts_forward_rows(&r8, QD, 0, tp) == 0;
        const int same = ok && memcmp(oq, of, (size_t)n * QD * sizeof(float)) == 0;
        const int moved = ok && memcmp(oq, o8, (size_t)n * QD * sizeof(float)) != 0;
        printf("  Q8_0 experts, %d row%s, F32 activations: %s the F32 copies' bits; 8-bit "
               "activations %s\n", n, n > 1 ? "s" : "", same ? "have" : "DO NOT have",
               moved ? "differ" : "are the same");
        TEST_ASSERT(same, "tn_q8_0_f32_activations: Q8_0 experts have F32 copies' bits");
        TEST_ASSERT(moved, "without tn_q8_0_f32_activations Q8_0 experts round to 8 bits");
    }
    threadpool_destroy(tp);
    free(q); free(f);
}

int main(void) {
    tn_simd_init();
    printf("=== MoE fused experts / Q8_0-activation kernels ===\n");
    RUN_TEST(test_q8_0_act_dots);
    RUN_TEST(test_q4k_vnni_matches_avx2);
    RUN_TEST(test_kquant_multi_dots);
    RUN_TEST(test_fused_matches_legacy);
    RUN_TEST(test_router_opts);
    RUN_TEST(test_ffn_rows_match_single);
    RUN_TEST(test_rows_external);
    RUN_TEST(test_rows_partial);
    RUN_TEST(test_gpt_oss_experts);
    RUN_TEST(test_mxfp4_be_experts);
    RUN_TEST(test_x8_experts);
    RUN_TEST(test_kq_experts);
    RUN_TEST(test_float_experts);
    RUN_TEST(test_q8_0_f32_experts);
    TEST_SUMMARY();
}
