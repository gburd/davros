/*
 * tests/test_cu_ops.c: the CUDA module's GEMV and attention kernels on
 * synthetic data, without a model (2026-11-24). Needs a CUDA build (make
 * CUDA=1) and an NVIDIA GPU; skipped otherwise. DAVROS_CU_DEVICE=n picks
 * a device. Checked:
 *   1. the Q8_0 GEMV (cu_gemv_q8) at every row count 1..16, on dp4a and
 *      on int8 tensor cores (compute 8.0 on): every row has the bits of
 *      the dp4a kernel's one-row result, with acc set too, and the
 *      one-row result is within float rounding of a double reference;
 *      d = 200 and 40 blocks per row are not multiples of the kernels'
 *      tiles; and Q4_0 and Q5_0 kept in 4 and 5 bits (cu_gemv_q4_0) have
 *      the bits of the Q8_0 GEMV on the same weights converted to Q8_0 at
 *      every row count;
 *   2. prompt attention on tensor cores (cu_attention_rows) at head
 *      widths 64 and 128 against a double reference and against the
 *      one-row kernel (cu_attention), for runs whose context is not a
 *      multiple of the 64-position tile and a run split in three blocks;
 *   3. the one-row kernel, unsplit and split (64-position chunks), at
 *      head widths 64, 128 and 256, against the double reference; split
 *      in only the chunks the rows reach, the bits of split in all;
 *      parts 2 and 3 again on an 8-bit cache (--kv-type i8) that
 *      cu_kv_store writes, its codes and scales checked, the reference
 *      on the decoded values;
 *   4. the tensor-parallel all-reduce (cu_tp_allreduce) of 3 ranks as 3
 *      streams on the device, over 3 sync points (both buffer slots and a
 *      reuse): partials whose float sum depends on the order (1e8, -1e8
 *      and 1, rotated over the elements) and x starting at 1, so every
 *      rank's x must have the bits of x + the rank-order sum, computed on
 *      the host, and no wait may give up;
 *   5. the GEMV on f32 activations (cu_gemv) over F16, Q8_0, Q4_K, Q6_K, Q4_0, Q5_0
 *      weights in the module's device layouts: every row count 1..16 has
 *      the one-row bits (the counts take 1, 2 and 4 weight rows a warp),
 *      with acc set too, and one row is within float rounding of a double
 *      reference on the dequantized weights; and Q4_K and Q6_K on 8-bit
 *      activations in blocks of 32 (cu_quant_q8, cu_gemv_kq8) the same,
 *      the reference on activations rounded here (round_q8), in each
 *      form of cutting a step (cu_kq8_form), and the quantizer's bytes
 *      those of round_rows; the same GEMV over three weights in one
 *      launch (cu_gemv_kq8_segs) gives each output the bits of its own
 *      launch, and over Q4_K and Q6_K experts
 *      (cu_moe_gemv_kq8, gathered and scattered entries) each entry the
 *      bits cu_gemv_kq8 gives its row on its expert;
 *   6. the K-quant GEMM on F16 tensor cores (cu_kq_gemm) over Q4_K, Q6_K,
 *      Q8_0, Q4_0 and Q5_0 weights: every row count 1..CU_KQ_MAX_ROWS has the one-row
 *      bits, acc adds, one row is within float rounding of a double
 *      reference on the F16-rounded weights and activations, and a step
 *      past CU_KQ_MAX_ROWS rows is refused;
 *   7. routed experts (cu_moe_route, cu_moe_sort, cu_moe_gemv) for 16 rows
 *      of 6 experts, top 2: the picks are the host's top-k, every entry's
 *      output is within float rounding of a double reference through its
 *      expert's dequantized Q4_K weights, and each row count 1..16 gives
 *      its entries the 16-row step's bits;
 *   7a. decode steps' routed experts switch from the 8-bit GEMV to
 *      cu_moe_gemm by entries per expert (cu_moe_gemm_from);
 *   7b. the router (cu_moe_route) has the thread-per-row kernel's
 *      (cu_moe_route_ref) picks and weights, bit for bit, for 8 to 512
 *      experts, top 1 to 8, all three gatings, with and without a bias,
 *      on logits with exact ties and with near ties;
 *  7c. Qwen4's sparse attention indexer (cu_qsa_store, cu_qsa_pick) against
 *      qwen4_qsa: the picked cells of every row of 2 slots x 300 positions
 *      in steps of 1 to 7 rows, and the pooled keys;
 *   8. the norm and the SiLU-multiply with F16 outputs (cu_rmsnorm_h,
 *      cu_act_mul_h): the F16 has cu_f32_to_f16's bits of cu_rmsnorm's and
 *      cu_act_mul's F32, saturated at 65504, and the F32 they write (only
 *      the rows or elements asked for) has those functions' bits; cu_rmsnorm
 *      and cu_hc_norm against a host model of their summation order;
 *  10. the Gated DeltaNet scan (cu_q35_delta, a block per v-head and slot)
 *      and short conv (cu_q35_conv, the rows in parallel) on a step of
 *      three slots: the outputs, states and histories of cu_q35_delta_ref
 *      and cu_q35_conv_ref, bit for bit.
 * The KV cache has two slots and two layers and the rows use slot 1,
 * layer 1, so the cache offsets are exercised.
 */
#include "test_harness.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(DAVROS_HAS_CUDA)
#include "backend/to_q8_0.h"
#include "core/gguf_quant.h"
#include "math/rope.h"
#include "math/simd_dispatch.h"
#include "sampling/sampling.h"
#include "transformer/moe_router.h"
#include "transformer/mxfp4_dot.h"
#include "transformer/qwen4_qsa.h"
#include "cuda/cu_compat.h"
#include "cuda/cu_kernels.h"

const char *__asan_default_options(void);
const char *__asan_default_options(void) { return "protect_shadow_gap=0"; }   /* see test_cu_model.c */

/* Relative L2 bound for attention through F16 operands (Q, P rounded to
 * F16 on the tensor cores): test_cu_model's GEMM_MAX_REL. */
#define ATTN_MAX_REL 1e-2
/* The one-row kernel works in F32 on F16 K and V. */
#define ATTN1_MAX_REL 1e-4

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

/* Uniform in [-1, 1). */
static float frand(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((g_rng >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

static float half_bits_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu, u;
    if (e == 0) {
        float f = ldexpf((float)m, -24);
        return s ? -f : f;
    }
    u = e == 31 ? s | 0x7f800000u | (m << 13) : s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void *dev_copy(const void *h, size_t bytes) {
    void *p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return NULL;
    if (h && cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(p); return NULL; }
    return p;
}

/* The errors below are infinite, not NaN, when an output or the error is
 * not finite: "e > worst" and fmax() both pass over a NaN, so a NaN error
 * would leave worst at 0 and pass every bound. */
static double rel_l2(const float *a, const double *b, size_t n) {
    double num = 0, den = 0;
    int finite = 1;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
        finite &= isfinite(a[i]) != 0;
    }
    const double e = sqrt(num / (den > 0 ? den : 1));
    return finite && isfinite(e) ? e : INFINITY;
}

static double rel_l2f(const float *a, const float *b, size_t n) {
    double num = 0, den = 0;
    int finite = 1;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += (double)b[i] * b[i];
        finite &= isfinite(a[i]) != 0;
    }
    const double e = sqrt(num / (den > 0 ? den : 1));
    return finite && isfinite(e) ? e : INFINITY;
}

/* |got - want|, infinite when either is not finite. */
static double abs_err(double got, double want) {
    const double e = fabs(got - want);
    return isfinite(got) && isfinite(e) ? e : INFINITY;
}

/* ── Part 1: the Q8_0 GEMV ─────────────────────────────────────────────── */

enum { GN = 1280, GD = 200, GR = 16 };

/* out [rows][GD] of the GEMV over the first rows of x [GR][GN]: the
 * activations quantized for exactly those rows (their layout depends on
 * the row count). Returns 0 or -1. */
static int g_mma;   /* the device runs the tensor-core GEMV (cu_gemv_q8_mma_usable) */

static int gemv_rows(const void *w, const float *x_d, void *xq_d, float *out_d, float *out, int rows, int acc) {
    if (cu_quant_q8(NULL, x_d, xq_d, GN, rows) != 0) return -1;
    if (cu_gemv_q8(NULL, w, xq_d, out_d, GN, GD, rows, acc, g_mma) != 0) return -1;
    return cudaMemcpy(out, out_d, (size_t)rows * GD * 4, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
}

/* The reference for cu_quant_q8: 32 activations as codes q, their scale
 * returned (amax / 127, round to nearest even). round_rows: rows x n of
 * them as cu_quant_q8 lays them out, CU_Q8_BYTES(rows, n) at xq. */
static float round_q8(const float *x, int8_t *q) {
    float amax = 0;
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(x[i]));
    const float id = amax > 0 ? 127.0f / amax : 0.0f;
    for (int i = 0; i < 32; i++) {
        const int c = (int)nearbyintf(x[i] * id);
        q[i] = (int8_t)(c > 127 ? 127 : c < -127 ? -127 : c);
    }
    return amax / 127.0f;
}

static void round_rows(const float *x, int rows, int n, int8_t *xq) {
    const size_t blocks = (size_t)rows * (n / 32);
    float *sc = (float *)(void *)(xq + blocks * 32);
    int16_t *su = (int16_t *)(void *)(sc + blocks);
    for (size_t b = 0; b < blocks; b++) {
        int sum = 0;
        sc[b] = round_q8(x + b * 32, xq + b * 32);
        for (int i = 0; i < 32; i++) sum += xq[b * 32 + i];
        su[b] = (int16_t)sum;
    }
}

/* cu_quant_q8 against round_rows at widths that leave its last warp (8
 * blocks) and its last thread block part-filled, and nothing written past
 * the result. */
static void quant_widths(void) {
    static const int ns[] = { 32, 96, 576, 1536 }, rs[] = { 1, 3, 16 };
    enum { NMAX = 1536, RMAX = 16, PAD = 64 };
    const size_t cap = CU_Q8_BYTES(RMAX, NMAX) + PAD;
    float *x = (float *)malloc((size_t)RMAX * NMAX * 4);
    int8_t *ref = (int8_t *)malloc(cap), *got = (int8_t *)malloc(cap);
    for (int i = 0; x && i < RMAX * NMAX; i++) x[i] = i / 32 % 5 == 4 ? 0.0f : frand() * (i % 7);
    void *x_d = x ? dev_copy(x, (size_t)RMAX * NMAX * 4) : NULL, *xq_d = dev_copy(NULL, cap);
    int ok = ref && got && x_d && xq_d, same = 0, total = 0;
    for (size_t a = 0; ok && a < sizeof(ns) / sizeof(*ns); a++)
        for (size_t b = 0; ok && b < sizeof(rs) / sizeof(*rs); b++, total++) {
            memset(ref, 0x5a, cap);
            ok = cudaMemcpy(xq_d, ref, cap, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cu_quant_q8(NULL, (const float *)x_d, xq_d, ns[a], rs[b]) == 0 &&
                 cudaMemcpy(got, xq_d, cap, cudaMemcpyDeviceToHost) == cudaSuccess;
            round_rows(x, rs[b], ns[a], ref);
            same += ok && memcmp(got, ref, cap) == 0;
        }
    printf("  cu_quant_q8 at 1 to 48 blocks a row: %d/%d shapes the reference's bytes\n", same,
           total);
    TEST_ASSERT(ok && same == total,
                "cu_quant_q8: codes, scales and code sums of the reference, nothing past them");
    cudaFree(x_d); cudaFree(xq_d);
    free(x); free(ref); free(got);
}

/* The double reference of one row: dequantized weights times the row's
 * activations as cu_quant_q8 rounds them. */
static void gemv_ref(const int8_t *wq, const uint16_t *ws, const float *x, double *ref) {
    for (int j = 0; j < GD; j++) {
        double s = 0;
        for (int b = 0; b < GN / 32; b++) {
            int8_t qx[32];
            const float dx = round_q8(x + b * 32, qx);
            double t = 0;
            for (int i = 0; i < 32; i++) t += (double)wq[(size_t)j * GN + b * 32 + i] * qx[i];
            s += t * half_bits_to_float(ws[(size_t)j * (GN / 32) + b]) * dx;
        }
        ref[j] = s;
    }
}

static void gemv_parts(void) {
    size_t wbytes = (size_t)GD * GN + (size_t)GD * (GN / 32) * 2;
    unsigned char *wh = (unsigned char *)malloc(wbytes);
    float *x = (float *)malloc((size_t)GR * GN * 4), *one = (float *)malloc((size_t)GR * GD * 4);
    float *out = (float *)malloc((size_t)GR * GD * 4);
    double *ref = (double *)malloc((size_t)GD * sizeof(double));
    int8_t *wq = (int8_t *)wh;
    uint16_t *ws = (uint16_t *)(wh + (size_t)GD * GN);
    for (size_t i = 0; i < (size_t)GD * GN; i++) wq[i] = (int8_t)(int)(frand() * 127.0f);
    for (size_t i = 0; i < (size_t)GD * (GN / 32); i++) ws[i] = dv_float_to_half(0.002f + 0.001f * frand());
    for (size_t i = 0; i < (size_t)GR * GN; i++) x[i] = frand() * (1.0f + (float)(i % 7));
    void *w_d = dev_copy(wh, wbytes);
    float *x_d = (float *)dev_copy(x, (size_t)GR * GN * 4), *out_d = (float *)dev_copy(NULL, (size_t)GR * GD * 4);
    void *xq_d = dev_copy(NULL, CU_Q8_BYTES(GR, GN));
    TEST_ASSERT(w_d && x_d && out_d && xq_d, "GEMV buffers on the device");
    if (!w_d || !x_d || !out_d || !xq_d) goto done;

    /* The baseline: each row alone on dp4a. */
    int prev = cu_gemv_q8_mma_rows(0);
    for (int k = 0; k < GR; k++) {
        int ok = cu_quant_q8(NULL, x_d + (size_t)k * GN, xq_d, GN, 1) == 0 &&
                 cu_gemv_q8(NULL, w_d, xq_d, out_d, GN, GD, 1, 0, 0) == 0 &&
                 cudaMemcpy(one + (size_t)k * GD, out_d, GD * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        TEST_ASSERT(ok, "one-row dp4a GEMV");
    }
    double worst = 0;
    for (int k = 0; k < GR; k++) {
        gemv_ref(wq, ws, x + (size_t)k * GN, ref);
        double e = rel_l2(one + (size_t)k * GD, ref, GD);
        if (e > worst) worst = e;
    }
    printf("  Q8_0 GEMV one row vs the double reference: relative L2 %.2e\n", worst);
    TEST_ASSERT(worst < 1e-5, "Q8_0 GEMV matches the double reference");

    /* Every row count on each kernel: the baseline's bits. */
    int have_mma = cu_gemv_q8_mma_usable();
    for (int mode = 0; mode < 1 + have_mma; mode++) {
        g_mma = mode;
        cu_gemv_q8_mma_rows(mode ? 1 : 0);
        int same = 0, total = 0;
        for (int r = 1; r <= GR; r++) {
            TEST_ASSERT(gemv_rows(w_d, x_d, xq_d, out_d, out, r, 0) == 0, "GEMV step");
            for (int k = 0; k < r; k++, total++)
                same += memcmp(out + (size_t)k * GD, one + (size_t)k * GD, GD * 4) == 0;
        }
        printf("  Q8_0 GEMV %s, 1..16 rows: %d/%d rows bit-identical to one-row dp4a\n",
               mode ? "on tensor cores" : "on dp4a", same, total);
        TEST_ASSERT(same == total, mode ? "tensor-core GEMV: the one-row dp4a bits at every row count"
                                        : "dp4a GEMV: the one-row bits at every row count");
        /* acc: out = out + W x, from the baseline itself (exactly 2x). */
        float *twice = (float *)malloc((size_t)GR * GD * 4);
        TEST_ASSERT(cudaMemcpy(out_d, one, (size_t)GR * GD * 4, cudaMemcpyHostToDevice) == cudaSuccess,
                    "acc input");
        TEST_ASSERT(gemv_rows(w_d, x_d, xq_d, out_d, twice, GR, 1) == 0, "GEMV step with acc");
        int ok = 1;
        for (size_t i = 0; i < (size_t)GR * GD; i++) ok &= twice[i] == one[i] + one[i];
        TEST_ASSERT(ok, mode ? "tensor-core GEMV adds into out (acc)" : "dp4a GEMV adds into out (acc)");
        free(twice);
    }
    if (!have_mma) printf("  (no int8 tensor-core GEMV on this device) skipped\n");
    cu_gemv_q8_mma_rows(prev > 0 ? prev : 0);
    /* Q4_0 and Q5_0 kept in 4 and 5 bits (cu_gemv_q4_0) against cu_gemv_q8 on
     * the same weights as Q8_0 (codes nibble - 8, or with the fifth bit - 16,
     * the scales): the same bits at every row count, as the exact Q4_0- and
     * Q5_0-to-Q8_0 conversions promise. */
    for (int q5 = 0; q5 < 2; q5++) {
        const size_t e = (size_t)GD * GN, nb = e / 32;
        size_t w4b = e / 2 + nb * (q5 ? 6 : 2);
        unsigned char *w4 = (unsigned char *)malloc(w4b);
        void *w4_d = NULL;
        float *q8o = (float *)malloc((size_t)GR * GD * 4);
        int same4 = 0, total4 = 0, ok4 = w4 && q8o;
        for (size_t i = 0; ok4 && i < e / 2 + (q5 ? nb * 4 : 0); i++)
            w4[i] = (unsigned char)(int)((frand() + 1.0f) * 127.5f);
        /* The Q8_0 form in wh: block b's codes at element b * 32, its scale kept. */
        for (size_t b = 0; ok4 && b < nb; b++) {
            uint32_t qh = 0;
            if (q5) memcpy(&qh, w4 + e / 2 + b * 4, 4);
            memcpy(w4 + e / 2 + (q5 ? nb * 4 : 0) + b * 2, ws + b, 2);
            for (int i = 0; i < 16; i++) {
                int lo = (w4[b * 16 + i] & 15) | (int)(((qh >> i) & 1u) << 4);
                int hi = (w4[b * 16 + i] >> 4) | (int)(((qh >> (i + 16)) & 1u) << 4);
                wq[b * 32 + i] = (int8_t)(lo - (q5 ? 16 : 8));
                wq[b * 32 + 16 + i] = (int8_t)(hi - (q5 ? 16 : 8));
            }
        }
        ok4 = ok4 && (w4_d = dev_copy(w4, w4b)) != NULL &&
              cudaMemcpy(w_d, wh, wbytes, cudaMemcpyHostToDevice) == cudaSuccess;
        for (int r = 1; ok4 && r <= GR; r++) {
            ok4 = cu_quant_q8(NULL, x_d, xq_d, GN, r) == 0 &&
                  cu_gemv_q8(NULL, w_d, xq_d, out_d, GN, GD, r, 0, 0) == 0 &&
                  cudaMemcpy(q8o, out_d, (size_t)r * GD * 4, cudaMemcpyDeviceToHost) ==
                      cudaSuccess &&
                  cu_gemv_q4_0(NULL, w4_d, q5 ? CU_WT_Q5_0 : CU_WT_Q4_0, xq_d, out_d, GN, GD, r,
                               0) == 0 &&
                  cudaMemcpy(out, out_d, (size_t)r * GD * 4, cudaMemcpyDeviceToHost) ==
                      cudaSuccess;
            for (int k = 0; ok4 && k < r; k++, total4++)
                same4 += memcmp(out + (size_t)k * GD, q8o + (size_t)k * GD, GD * 4) == 0;
        }
        printf("  %s GEMV in %d bits, 1..16 rows: %d/%d rows bit-identical to Q8_0 on the "
               "converted weights\n", q5 ? "Q5_0" : "Q4_0", q5 ? 5 : 4, same4, total4);
        TEST_ASSERT(ok4 && same4 == total4 && total4 == GR * (GR + 1) / 2,
                    "Q4_0 and Q5_0 GEMV: the bits of the Q8_0 GEMV on the converted weights");
        cudaFree(w4_d);
        free(w4); free(q8o);
    }
done:
    cudaFree(w_d); cudaFree(x_d); cudaFree(out_d); cudaFree(xq_d);
    free(wh); free(x); free(one); free(out); free(ref);
}

/* ── Parts 2 and 3: attention ──────────────────────────────────────────── */

enum { A_SLOTS = 2, A_LAYERS = 2, A_SEQ = 320, A_SLOT = 1, A_LAYER = 1 };

typedef struct {
    int hd, nq, nk;
    uint16_t *kh, *vh;    /* the cache on the host, F16 bits (8-bit: its decoded values as F16) */
    void *kc, *vc;        /* and on the device */
    float *kd, *vd;       /* 8-bit: the decoded values on the host (the reference's) */
    CuKvScales sc;        /* 8-bit: the device's scales; sc.k NULL for an F16 cache */
    int big_t;            /* 8-bit: a position whose K holds 70000, past F16's range */
} AttnCase;

/* The cache in blocks of CU_KV_BS positions with the fixed table (cu_kernels.h): slot s's
 * position t in block s x A_BLOCKS + t / CU_KV_BS; in a block, layer l's head h at
 * ((block x A_LAYERS + l) x nk + h) x CU_KV_BS positions of hd. */
enum { A_BLOCKS = (A_SEQ + CU_KV_BS - 1) / CU_KV_BS };
static size_t cache_at(int nk, int hd, int slot, int l, int h, int t) {
    const size_t b = (size_t)slot * A_BLOCKS + (size_t)(t / CU_KV_BS);
    return (((b * A_LAYERS + (size_t)l) * (size_t)nk + (size_t)h) * CU_KV_BS +
            (size_t)(t % CU_KV_BS)) * (size_t)hd;
}

static size_t kv_at(const AttnCase *c, int kvh, int t) {
    return cache_at(c->nk, c->hd, A_SLOT, A_LAYER, kvh, t);
}

/* The rows' block tables on the device (cu_kernels.h's layout) for rows of slots slot[] at
 * positions pos[]: each row its own entries, for every block of its slot. cudaFree it. */
static int *tables_dev(const int *slot, int rows) {
    const size_t ints = (size_t)rows * (1 + A_BLOCKS);
    int *t = (int *)malloc(ints * 4);
    if (!t) return NULL;
    for (int r = 0; r < rows; r++) {
        const int first = rows + r * A_BLOCKS;
        t[r] = first - r;
        for (int i = 0; i < A_BLOCKS; i++) t[first + i] = slot[r] * A_BLOCKS + i;
    }
    int *d = (int *)dev_copy(t, ints * 4);
    free(t);
    return d;
}

/* Element i of the host cache: F16 bits h, or the 8-bit cache's decoded d,
 * saturated at +-65504 when sat (as the prompt kernel stages it). */
static double kv_val(const AttnCase *c, const uint16_t *h, const float *d, size_t i, int sat) {
    double x = c->sc.k ? (double)d[i] : (double)half_bits_to_float(h[i]);
    return sat ? fmin(fmax(x, -65504.0), 65504.0) : x;
}

/* A run's sliding window (0: none) and sink logits (NULL: none), on the host. */
typedef struct { int window; const float *sinks; } AttnOpt;

/* out [rows][nq][hd] for rows at positions pos[] of slot A_SLOT; with opt, over the last
 * opt->window positions and opt->sinks[h] in each head's sum. */
static void attn_ref(const AttnCase *c, const float *q, const int *pos, int rows, int sat,
                     const AttnOpt *opt, double *out) {
    int G = c->nq / c->nk;
    double scale = 1.0 / sqrt((double)c->hd);
    double *sc = (double *)malloc((size_t)A_SEQ * sizeof(double));
    const int win = opt ? opt->window : 0;
    const float *sinks = opt ? opt->sinks : NULL;
    for (int r = 0; r < rows; r++)
        for (int h = 0; h < c->nq; h++) {
            const float *qq = q + ((size_t)r * c->nq + h) * c->hd;
            const int t0 = win > 0 && pos[r] + 1 > win ? pos[r] + 1 - win : 0;
            double mx = sinks ? sinks[h] : -1e300, sum = 0;
            for (int t = t0; t <= pos[r]; t++) {
                const size_t at = kv_at(c, h / G, t);
                double s = 0;
                for (int e = 0; e < c->hd; e++)
                    s += (double)qq[e] * kv_val(c, c->kh, c->kd, at + e, sat);
                sc[t] = s * scale;
                if (sc[t] > mx) mx = sc[t];
            }
            if (sinks) sum = exp(sinks[h] - mx);
            for (int t = t0; t <= pos[r]; t++) { sc[t] = exp(sc[t] - mx); sum += sc[t]; }
            double *o = out + ((size_t)r * c->nq + h) * c->hd;
            for (int e = 0; e < c->hd; e++) o[e] = 0;
            for (int t = t0; t <= pos[r]; t++) {
                const size_t at = kv_at(c, h / G, t);
                for (int e = 0; e < c->hd; e++)
                    o[e] += sc[t] / sum * kv_val(c, c->vh, c->vd, at + e, sat);
            }
        }
    free(sc);
}

/* The 8-bit cache of c, written on the device by cu_kv_store from F32
 * K and V (every slot, layer and position, one position per call), then
 * its codes and scales decoded on the host into kd and vd. Checks the
 * codes against amax / 127 per 32 elements, rounded half to even. */
static int attn_case_q8(AttnCase *c, size_t n) {
    const int kvd = c->nk * c->hd, rows = A_SLOTS * A_SEQ;
    float *k = (float *)malloc(n * 4), *v = (float *)malloc(n * 4);
    int8_t *kq = (int8_t *)malloc(n), *vq = (int8_t *)malloc(n);
    uint16_t *ks = (uint16_t *)malloc(n / 32 * 2), *vs = (uint16_t *)malloc(n / 32 * 2);
    int *pos = (int *)malloc((size_t)rows * 4), *slot = (int *)malloc((size_t)rows * 4);
    c->kd = (float *)malloc(n * 4);
    c->vd = (float *)malloc(n * 4);
    c->kc = dev_copy(NULL, n);
    c->vc = dev_copy(NULL, n);
    c->sc.k = dev_copy(NULL, n / 32 * 2);
    c->sc.v = dev_copy(NULL, n / 32 * 2);
    int ok = k && v && kq && vq && ks && vs && pos && slot && c->kd && c->vd && c->kc && c->vc &&
             c->sc.k && c->sc.v;
    /* Rows [slot * A_SEQ + t] of kvd values: layer l's rows go in with a
     * cu_kv_store per layer, every slot and position in one call. */
    float *kr = (float *)malloc((size_t)rows * kvd * 4),
          *vr = (float *)malloc((size_t)rows * kvd * 4);
    float *kr_d = (float *)dev_copy(NULL, (size_t)rows * kvd * 4),
          *vr_d = (float *)dev_copy(NULL, (size_t)rows * kvd * 4);
    int *pos_d = NULL, *slot_d = NULL;
    for (int i = 0; ok && i < rows; i++) { slot[i] = i / A_SEQ; pos[i] = i % A_SEQ; }
    ok = ok && kr && vr && kr_d && vr_d && (pos_d = (int *)dev_copy(pos, (size_t)rows * 4)) &&
         (slot_d = tables_dev(slot, rows));
    /* Planted in the slot the attention cases read: a K element exactly 0 at
     * position 0, an all-zero V block at 1, and at big_t a K element whose
     * block decodes past F16's range (only the 100..229 run reaches it). */
    const size_t row0 = (size_t)A_SLOT * A_SEQ;
    c->big_t = 200;
    for (int l = 0; ok && l < A_LAYERS; l++) {
        for (int i = 0; i < rows * kvd; i++) { kr[i] = 3.0f * frand(); vr[i] = 3.0f * frand(); }
        kr[row0 * kvd + 5] = 0.0f;
        for (int e = 0; e < 32; e++) vr[(row0 + 1) * kvd + e] = 0.0f;
        kr[(row0 + (size_t)c->big_t) * kvd + 7] = 70000.0f;
        for (int i = 0; i < rows; i++)
            for (int h = 0; h < c->nk; h++)
                for (int e = 0; e < c->hd; e++) {
                    size_t o = cache_at(c->nk, c->hd, slot[i], l, h, pos[i]) + e;
                    k[o] = kr[(size_t)i * kvd + h * c->hd + e];
                    v[o] = vr[(size_t)i * kvd + h * c->hd + e];
                }
        ok = cudaMemcpy(kr_d, kr, (size_t)rows * kvd * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(vr_d, vr, (size_t)rows * kvd * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cu_kv_store(NULL, kr_d, vr_d, c->kc, c->vc, &c->sc, pos_d, slot_d, rows, c->nk, c->hd,
                         A_SEQ, l * c->nk * c->hd, A_LAYERS * c->nk * c->hd) == 0;
    }
    ok = ok && cudaMemcpy(kq, c->kc, n, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(vq, c->vc, n, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(ks, c->sc.k, n / 32 * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(vs, c->sc.v, n / 32 * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
    int codes_ok = ok;
    for (size_t b = 0; ok && b < n / 32; b++) {
        const float *src[2] = { k + b * 32, v + b * 32 };
        const int8_t *q[2] = { kq + b * 32, vq + b * 32 };
        const uint16_t sb[2] = { ks[b], vs[b] };
        float *dst[2] = { c->kd + b * 32, c->vd + b * 32 };
        for (int j = 0; j < 2; j++) {
            float amax = 0.0f;
            for (int e = 0; e < 32; e++) amax = fmaxf(amax, fabsf(src[j][e]));
            float id = amax > 0.0f ? 127.0f / amax : 0.0f, f = half_bits_to_float(sb[j]);
            codes_ok &= sb[j] == dv_float_to_half(amax / 127.0f);
            for (int e = 0; e < 32; e++) {
                codes_ok &= q[j][e] ==
                            (int8_t)fminf(fmaxf(nearbyintf(src[j][e] * id), -127.0f), 127.0f);
                dst[j][e] = (float)q[j][e] * f;
            }
        }
    }
    TEST_ASSERT(codes_ok,
                "8-bit KV store: codes and scales are amax / 127 per 32, rounded half to even");
    free(k);
    free(v);
    free(kq);
    free(vq);
    free(ks);
    free(vs);
    free(pos);
    free(slot);
    free(kr);
    free(vr);
    cudaFree(kr_d); cudaFree(vr_d); cudaFree(pos_d); cudaFree(slot_d);
    return ok ? 0 : -1;
}

static int attn_case_init(AttnCase *c, int hd, int nq, int nk, int q8) {
    c->hd = hd; c->nq = nq; c->nk = nk;
    size_t n = (size_t)A_SLOTS * A_LAYERS * nk * A_SEQ * hd;
    if (q8) return attn_case_q8(c, n);
    c->kh = (uint16_t *)malloc(n * 2);
    c->vh = (uint16_t *)malloc(n * 2);
    if (!c->kh || !c->vh) return -1;
    for (size_t i = 0; i < n; i++) { c->kh[i] = dv_float_to_half(frand()); c->vh[i] = dv_float_to_half(frand()); }
    c->kc = dev_copy(c->kh, n * 2);
    c->vc = dev_copy(c->vh, n * 2);
    return c->kc && c->vc ? 0 : -1;
}

static void attn_case_free(AttnCase *c) {
    free(c->kh); free(c->vh); free(c->kd); free(c->vd);
    cudaFree(c->kc); cudaFree(c->vc); cudaFree(c->sc.k); cudaFree(c->sc.v);
}

/* One run of nr rows at positions p0 .. p0 + nr - 1 of slot A_SLOT:
 * cu_attention_rows in blocks of up to CU_ATTN_RB rows, cu_attention
 * unsplit and split, each against the double reference. */
static void attn_run(const AttnCase *c, int p0, int nr, unsigned mask, const AttnOpt *opt) {
    size_t qn = (size_t)nr * c->nq * c->hd;
    float *q = (float *)malloc(qn * 4), *o_rows = (float *)malloc(qn * 4), *o_one = (float *)malloc(qn * 4);
    float *o_all = (float *)malloc(qn * 4);
    double *ref = (double *)malloc(qn * sizeof(double));
    double *ref_sat = (double *)malloc(qn * sizeof(double));
    int *pos = (int *)malloc((size_t)nr * sizeof(int)), *slot = (int *)malloc((size_t)nr * sizeof(int));
    int blocks[2 * 8], nb = 0;
    for (size_t i = 0; i < qn; i++) q[i] = 2.0f * frand();
    for (int r = 0; r < nr; r++) { pos[r] = p0 + r; slot[r] = A_SLOT; }
    for (int b = 0; b < nr && nb < 8; b += CU_ATTN_RB, nb++) {
        blocks[2 * nb] = b;
        blocks[2 * nb + 1] = nr - b < CU_ATTN_RB ? nr - b : CU_ATTN_RB;
    }
    /* The prompt kernel stages the cache as F16, saturated; the one-row
     * kernel reads it in f32. */
    attn_ref(c, q, pos, nr, 0, opt, ref);
    attn_ref(c, q, pos, nr, 1, opt, ref_sat);
    float scale = 1.0f / sqrtf((float)c->hd);
    float *q_d = (float *)dev_copy(q, qn * 4), *o_d = (float *)dev_copy(NULL, qn * 4);
    int *pos_d = (int *)dev_copy(pos, (size_t)nr * 4), *slot_d = tables_dev(slot, nr);
    int *blk_d = (int *)dev_copy(blocks, sizeof(blocks));
    enum { CHUNK = 64 };
    int n_split = (A_SEQ + CHUNK - 1) / CHUNK;
    float *part_d = (float *)dev_copy(NULL, (size_t)nr * c->nq * n_split * (c->hd + 2) * 4);
    float *sk_d = opt && opt->sinks ? (float *)dev_copy(opt->sinks, (size_t)c->nq * 4) : NULL;
    const CuAttnOpt dopt = { opt ? opt->window : 0, sk_d, 0.0f };
    char what[160], tag[48] = "";
    if (opt) snprintf(tag, sizeof(tag), " window %d%s", opt->window, opt->sinks ? " sinks" : "");
    if (!q_d || !o_d || !pos_d || !slot_d || !blk_d || !part_d || (opt && opt->sinks && !sk_d)) {
        TEST_ASSERT(0, "attention buffers on the device");
        goto done;
    }
    if (cu_attn_rows_ok(c->hd, mask)) {
        int ok = cu_attention_rows(NULL, q_d, c->kc, c->vc, c->sc.k ? &c->sc : NULL, pos_d, slot_d,
                                   o_d, blk_d, nb, c->nq, c->nk, c->hd, A_SEQ,
                                   A_LAYER * c->nk * c->hd, A_LAYERS * c->nk * c->hd, scale,
                                   &dopt) == 0 &&
                 cudaMemcpy(o_rows, o_d, qn * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        snprintf(what, sizeof(what), "prompt attention hd %d%s%s, rows %d..%d (%d blocks)", c->hd,
                 c->sc.k ? " 8-bit KV" : "", tag, p0, p0 + nr - 1, nb);
        TEST_ASSERT(ok, what);
        double e = rel_l2(o_rows, ref_sat, qn);
        printf("  %s: relative L2 %.2e vs the double reference\n", what, e);
        TEST_ASSERT(ok && e < ATTN_MAX_REL, what);
    } else if (c->hd <= 128) {
        printf("  (prompt attention hd %d not on this device) skipped\n", c->hd);
    }
    /* Unsplit, split in every chunk of the slot, and split in only the
     * chunks the rows' contexts reach: the last two give the same bits. */
    for (int split = 0; split < 3; split++) {
        int ns = split == 0 ? 1 : split == 1 ? n_split : (p0 + nr + CHUNK - 1) / CHUNK;
        int ok = cu_attention(NULL, q_d, c->kc, c->vc, c->sc.k ? &c->sc : NULL, pos_d, slot_d, o_d,
                              split ? part_d : NULL, nr, c->nq, c->nk, c->hd, A_SEQ,
                              A_LAYER * c->nk * c->hd, A_LAYERS * c->nk * c->hd, scale, ns, CHUNK,
                              NULL, &dopt) == 0 &&
                 cudaMemcpy(o_one, o_d, qn * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        snprintf(what, sizeof(what), "one-row attention hd %d%s%s G %d, rows %d..%d, %d split(s)",
                 c->hd, c->sc.k ? " 8-bit KV" : "", tag, c->nq / c->nk, p0, p0 + nr - 1, ns);
        double e = ok ? rel_l2(o_one, ref, qn) : 1;
        printf("  %s: relative L2 %.2e vs the double reference\n", what, e);
        TEST_ASSERT(ok && e < ATTN1_MAX_REL, what);
        if (split == 1 && o_all) memcpy(o_all, o_one, qn * 4);
    }
    TEST_ASSERT(o_all && memcmp(o_all, o_one, qn * 4) == 0,
                "split attention: the chunks past every row's context change no bit");
    if (cu_attn_rows_ok(c->hd, mask)) {
        double e = rel_l2f(o_rows, o_one, qn);
        printf("  prompt vs one-row attention hd %d: relative L2 %.2e\n", c->hd, e);
        TEST_ASSERT(e < ATTN_MAX_REL, "prompt attention matches the one-row kernel");
    }
done:
    cudaFree(q_d); cudaFree(o_d); cudaFree(pos_d); cudaFree(slot_d); cudaFree(blk_d); cudaFree(part_d);
    cudaFree(sk_d);
    free(q); free(o_rows); free(o_one); free(o_all); free(ref); free(ref_sat);
    free(pos); free(slot);
}

/* RoPE (row 5-09, 2026-12-09): cu_rope against math/rope.c's apply_rope_ex on 3 rows of 4 query
 * and 2 KV heads of width 128 at positions out to 40000, NEOX and NORM pairs, three settings:
 * plain, YaRN (factor 4 over an original context of 4096, amplitude 1.2) and partial rotary (96
 * of 128, the CPU rotating the packed rotated parts as qwen3moe_attention.c does). Both sides
 * compute the same f32 angles; sinf/cosf differ by a few ulp. */
static void rope_parts(void) {
    enum { NQ = 4, NK = 2, HD = 128, R = 3 };
    static const int ps[R] = { 0, 77, 40000 };
    float q[R * NQ * HD], k[R * NK * HD], g[R * (NQ + NK) * HD];
    float *q_d = (float *)dev_copy(NULL, sizeof(q)), *k_d = (float *)dev_copy(NULL, sizeof(k));
    int *p_d = (int *)dev_copy(ps, sizeof(ps));
    float *f_d = (float *)dev_copy(NULL, HD / 2 * 4);
    for (int c = 0; c < 6; c++) {
        const int layout = c & 1, kind = c / 2, rot = kind == 2 ? 96 : HD;
        CuRope r = { layout, rot, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0 };
        float corr[2] = { 0.0f, 0.0f }, freq[HD / 2];
        rope_precompute_freqs(freq, rot, 10000.0f);
        if (kind == 1) {   /* attention.c's bounds for these settings */
            r.freq_scale = 0.25f; r.ext_factor = 1.0f; r.attn_factor = 1.2f;
            const float lb = logf(10000.0f), pi = 3.14159265358979323846f;
            corr[0] = fmaxf(0.0f, floorf(HD * logf(4096.0f / (32.0f * 2.0f * pi)) / (2.0f * lb)));
            corr[1] = fminf(HD - 1.0f,
                            ceilf(HD * logf(4096.0f / (1.0f * 2.0f * pi)) / (2.0f * lb)));
            r.corr0 = corr[0]; r.corr1 = corr[1];
        }
        for (int i = 0; i < R * NQ * HD; i++) q[i] = 2.0f * frand();
        for (int i = 0; i < R * NK * HD; i++) k[i] = 2.0f * frand();
        int ok = q_d && k_d && p_d && f_d &&
                 cudaMemcpy(q_d, q, sizeof(q), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(k_d, k, sizeof(k), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(f_d, freq, (size_t)rot / 2 * 4,
                            cudaMemcpyHostToDevice) == cudaSuccess &&
                 cu_rope(NULL, q_d, k_d, p_d, f_d, R, NQ, NK, HD, &r) == 0 &&
                 cudaMemcpy(g, q_d, sizeof(q), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(g + R * NQ * HD, k_d, sizeof(k), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int row = 0; row < R; row++) {
            float pq[NQ * HD], pk[NK * HD];
            float *qr = q + row * NQ * HD, *kr = k + row * NK * HD;
            for (int h = 0; h < NQ; h++) memcpy(pq + h * rot, qr + h * HD, (size_t)rot * 4);
            for (int h = 0; h < NK; h++) memcpy(pk + h * rot, kr + h * HD, (size_t)rot * 4);
            apply_rope_ex(pq, pk, freq, rot, ps[row], NQ, NK, r.freq_scale, r.ext_factor,
                          r.attn_factor, corr, layout);
            for (int h = 0; h < NQ; h++) memcpy(qr + h * HD, pq + h * rot, (size_t)rot * 4);
            for (int h = 0; h < NK; h++) memcpy(kr + h * HD, pk + h * rot, (size_t)rot * 4);
        }
        double worst = 0;
        for (int i = 0; i < R * NQ * HD; i++) worst = fmax(worst, abs_err(g[i], q[i]));
        for (int i = 0; i < R * NK * HD; i++)
            worst = fmax(worst, abs_err(g[R * NQ * HD + i], k[i]));
        static const char *const kn[3] = { "plain", "YaRN", "partial rotary 96 of 128" };
        char what[96];
        snprintf(what, sizeof(what), "cu_rope (%s, %s pairs) matches rope.c", kn[kind],
                 layout ? "NEOX" : "NORM");
        printf("  %s: worst |gpu - cpu| %.2e\n", what, worst);
        TEST_ASSERT(ok && worst < 1e-5, what);
    }
    cudaFree(q_d); cudaFree(k_d); cudaFree(p_d); cudaFree(f_d);
}

/* ── Part 4: the tensor-parallel all-reduce ────────────────────────────── */

/* Part 10: cu_q35_delta (a block per v-head and slot, row 5-276) against
 * cu_q35_delta_ref (a block per v-head, the step's rows one after another)
 * on a step of three slots: slot 0 a decode row, slot 2 a 40-row prompt
 * continuing its state, slot 3 a new sequence of 9 rows (position 0), slot
 * 1 absent, the device rows in another order than the step's. Qwen4's
 * shapes: nk 2, nv 4 (block heads off), sigmoid gate. The outputs and every
 * slot's state, bit for bit. */
static void q35_scan_parts(void) {
    enum { NK = 2, NV = 4, SS = 128, NS = 4, NL = 2, LI = 1, R = 50 };
    const size_t C = (size_t)(2 * NK + NV) * SS, sts = (size_t)NS * NL * NV * SS * SS;
    float *xc = (float *)malloc((size_t)R * C * 4);
    float *z = (float *)malloc((size_t)R * NV * SS * 4);
    float *bt = (float *)malloc((size_t)R * NV * 4), *al = (float *)malloc((size_t)R * NV * 4);
    float *s0 = (float *)malloc(sts * 4), *o1 = (float *)malloc((size_t)R * NV * SS * 4);
    float *o2 = (float *)malloc((size_t)R * NV * SS * 4), *t1 = (float *)malloc(sts * 4);
    float *t2 = (float *)malloc(sts * 4), av[NV], dt[NV], nw[SS];
    int pos[R], slot[R], ord[R];
    int ok = xc && z && bt && al && s0 && o1 && o2 && t1 && t2;
    for (size_t i = 0; ok && i < (size_t)R * C; i++) xc[i] = frand();
    for (size_t i = 0; ok && i < (size_t)R * NV * SS; i++) z[i] = 2.0f * frand();
    for (int i = 0; ok && i < R * NV; i++) { bt[i] = 2.0f * frand(); al[i] = 2.0f * frand(); }
    for (size_t i = 0; ok && i < sts; i++) s0[i] = 0.1f * frand();
    for (int h = 0; h < NV; h++) { av[h] = -0.5f - 0.25f * (frand() + 1.0f); dt[h] = frand(); }
    for (int i = 0; i < SS; i++) nw[i] = 1.0f + 0.5f * frand();
    /* Step order: slot 0's decode row, slot 2's 40 rows, slot 3's 9. */
    for (int k = 0; k < R; k++) {
        if (k == 0) { slot[k] = 0; pos[k] = 17; }
        else if (k <= 40) { slot[k] = 2; pos[k] = 100 + k - 1; }
        else { slot[k] = 3; pos[k] = k - 41; }
        ord[k] = (k * 7) % R;   /* device rows in another order than the step's */
    }
    int dpos[R], dslot[R];
    for (int k = 0; k < R; k++) { dpos[ord[k]] = pos[k]; dslot[ord[k]] = slot[k]; }
    float *xc_d = ok ? (float *)dev_copy(xc, (size_t)R * C * 4) : NULL;
    float *z_d = ok ? (float *)dev_copy(z, (size_t)R * NV * SS * 4) : NULL;
    float *bt_d = ok ? (float *)dev_copy(bt, (size_t)R * NV * 4) : NULL;
    float *al_d = ok ? (float *)dev_copy(al, (size_t)R * NV * 4) : NULL;
    float *st_d = (float *)dev_copy(NULL, sts * 4);
    float *o_d = (float *)dev_copy(NULL, (size_t)R * NV * SS * 4);
    float *a_d = (float *)dev_copy(av, sizeof(av)), *dt_d = (float *)dev_copy(dt, sizeof(dt));
    float *nw_d = (float *)dev_copy(nw, sizeof(nw));
    int *p_d = (int *)dev_copy(dpos, sizeof(dpos)), *s_d = (int *)dev_copy(dslot, sizeof(dslot));
    int *ord_d = (int *)dev_copy(ord, sizeof(ord));
    ok = ok && xc_d && z_d && bt_d && al_d && st_d && o_d && a_d && dt_d && nw_d && p_d && s_d &&
         ord_d;
    for (int pass = 0; ok && pass < 2; pass++) {
        ok = cudaMemcpy(st_d, s0, sts * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemset(o_d, 0, (size_t)R * NV * SS * 4) == cudaSuccess &&
             (pass ? cu_q35_delta(NULL, xc_d, z_d, bt_d, al_d, st_d, o_d, a_d, dt_d, nw_d, p_d,
                                  s_d, ord_d, R, NK, NV, LI, NL, 0, 1, 1e-6f, NS)
                   : cu_q35_delta_ref(NULL, xc_d, z_d, bt_d, al_d, st_d, o_d, a_d, dt_d, nw_d,
                                      p_d, s_d, ord_d, R, NK, NV, LI, NL, 0, 1, 1e-6f)) == 0 &&
             cudaMemcpy(pass ? o2 : o1, o_d, (size_t)R * NV * SS * 4, cudaMemcpyDeviceToHost) ==
                 cudaSuccess &&
             cudaMemcpy(pass ? t2 : t1, st_d, sts * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    const int same_out = ok && memcmp(o1, o2, (size_t)R * NV * SS * 4) == 0;
    const int same_state = ok && memcmp(t1, t2, sts * 4) == 0;
    printf("  Gated DeltaNet scan, 3 slots of %d rows: outputs %s, states %s "
           "cu_q35_delta_ref's\n", R, same_out ? "equal" : "differ from",
           same_state ? "equal" : "differ from");
    TEST_ASSERT(ok, "Gated DeltaNet scan steps");
    TEST_ASSERT(same_out, "cu_q35_delta: the outputs of cu_q35_delta_ref, bit for bit");
    TEST_ASSERT(same_state, "cu_q35_delta: the states of cu_q35_delta_ref, bit for bit");
    /* The short conv on the same step (the rows in parallel, row 5-276)
     * against cu_q35_conv_ref: outputs and every slot's history, bit for
     * bit; 4 taps, the q | k | v width as channels. Then LFM2's gated form
     * (row 5-271) over a third of those channels, each row's [b | c | x] the
     * row's own C values. */
    enum { CK = 4 };
    const size_t hn = (size_t)NS * NL * (CK - 1) * C;
    float *kw = (float *)malloc((size_t)C * CK * 4), *h0 = (float *)malloc(hn * 4);
    float *c1 = (float *)malloc((size_t)R * C * 4), *c2 = (float *)malloc((size_t)R * C * 4);
    float *g1 = (float *)malloc(hn * 4), *g2 = (float *)malloc(hn * 4);
    int cok = ok && kw && h0 && c1 && c2 && g1 && g2;
    for (size_t i = 0; cok && i < (size_t)C * CK; i++) kw[i] = frand();
    for (size_t i = 0; cok && i < hn; i++) h0[i] = frand();
    float *kw_d = cok ? (float *)dev_copy(kw, (size_t)C * CK * 4) : NULL;
    float *h_d = (float *)dev_copy(NULL, hn * 4);
    float *co_d = (float *)dev_copy(NULL, (size_t)R * C * 4);
    cok = cok && kw_d && h_d && co_d;
    for (int gated = 0; gated < 2; gated++) {
        /* The whole step (the rows kernel), then its first 3 step rows alone
         * (slot 0's decode row and two of slot 2's: the one-pass kernel). */
        const int cw = gated ? (int)C / 3 : (int)C;
        int conv_out = cok, conv_hist = cok;
        for (int nr = R; cok && nr > 0; nr = nr == R ? 3 : 0) {
            for (int pass = 0; cok && pass < 2; pass++) {
                cok = cudaMemcpy(h_d, h0, hn * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemset(co_d, 0, (size_t)R * C * 4) == cudaSuccess &&
                      (pass ? cu_q35_conv(NULL, xc_d, co_d, h_d, kw_d, p_d, s_d, ord_d, nr, cw,
                                          CK, LI, NL, gated)
                            : cu_q35_conv_ref(NULL, xc_d, co_d, h_d, kw_d, p_d, s_d, ord_d, nr,
                                              cw, CK, LI, NL, gated)) == 0 &&
                      cudaMemcpy(pass ? c2 : c1, co_d, (size_t)R * C * 4,
                                 cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(pass ? g2 : g1, h_d, hn * 4, cudaMemcpyDeviceToHost) ==
                          cudaSuccess;
            }
            conv_out &= cok && memcmp(c1, c2, (size_t)R * C * 4) == 0;
            conv_hist &= cok && memcmp(g1, g2, hn * 4) == 0;
        }
        /* The gated form against the CPU's sum (nemotron_h.c's order, over the stored
         * history and the step's earlier rows): the 3-row pass left slot 0's decode row, a
         * row with a stored history, in row ord[0]. */
        double gerr = 0;
        if (gated && cok) {
            const int r = ord[0], sl = dslot[r];
            /* The kernel's strides at cw channels: rows of 3 cw, histories of cw. */
            const float *row = xc + (size_t)r * 3 * (size_t)cw;
            const float *hs = h0 + ((size_t)sl * NL + LI) * (CK - 1) * (size_t)cw;
            for (int c = 0; c < cw; c++) {
                const float *wc = kw + (size_t)c * CK;
                float acc = wc[CK - 1] * (row[c] * row[2 * cw + c]);
                for (int k = 0; k < CK - 1; k++) acc += wc[k] * hs[(size_t)k * cw + c];
                const double e = fabs((double)row[cw + c] * acc - c1[(size_t)r * cw + c]);
                if (e > gerr) gerr = e;
            }
        }
        printf("  %s, %d and 3 rows: outputs %s, histories %s cu_q35_conv_ref's\n",
               gated ? "LFM2's gated short conv" : "short conv", R,
               conv_out ? "equal" : "differ from", conv_hist ? "equal" : "differ from");
        TEST_ASSERT(conv_out, gated ? "cu_q35_conv gated: the outputs of cu_q35_conv_ref"
                                    : "cu_q35_conv: the outputs of cu_q35_conv_ref, bit for bit");
        TEST_ASSERT(conv_hist, gated ? "cu_q35_conv gated: the histories of cu_q35_conv_ref"
                                     : "cu_q35_conv: the histories of cu_q35_conv_ref, bit for "
                                       "bit");
        if (gated) {
            printf("  LFM2's gated short conv: a decode row against the CPU's sum, worst %.2e\n",
                   gerr);
            TEST_ASSERT(cok && gerr < 1e-5, "cu_q35_conv gated: c * conv(b * x) over the history");
        }
    }
    cudaFree(kw_d); cudaFree(h_d); cudaFree(co_d);
    free(kw); free(h0); free(c1); free(c2); free(g1); free(g2);
    cudaFree(xc_d); cudaFree(z_d); cudaFree(bt_d); cudaFree(al_d); cudaFree(st_d); cudaFree(o_d);
    cudaFree(a_d); cudaFree(dt_d); cudaFree(nw_d); cudaFree(p_d); cudaFree(s_d); cudaFree(ord_d);
    free(xc); free(z); free(bt); free(al); free(s0); free(o1); free(o2); free(t1); free(t2);
}

/* ── Part 4: the tensor-parallel all-reduce ────────────────────────────── */

enum { TPN = 3, TPC = 3 * 256 + 5, TPSTEPS = 3 };

/* Rank r's partial for element i at sync point k: one of 1e8, -1e8 and 1
 * (rotated by i and k, so each rank holds each in turn), or for every
 * fourth element a value of [-1, 1). The rank-order sum of the three big
 * ones is 1 or 0 depending on their order; added one at a time to x = 1
 * it is 1 or 2. */
static float tp_partial(int r, int i, int k, const float *noise) {
    static const float big[3] = { 1e8f, -1e8f, 1.0f };
    if (i % 4 == 3) return noise[((size_t)k * TPN + (size_t)r) * TPC + (size_t)i];
    return big[(r + i + k) % 3];
}

static void allreduce_parts(void) {
    cudaStream_t st[TPN] = { NULL };
    float *x_d[TPN] = { NULL }, *part_d[TPN] = { NULL };
    unsigned *counter_d[TPN] = { NULL };
    int *err_d[TPN] = { NULL };
    void *hbuf_h = NULL, *flags_h = NULL;
    float *hbuf_d = NULL;
    unsigned *flags_d = NULL;
    float *noise = (float *)malloc((size_t)TPSTEPS * TPN * TPC * sizeof(float));
    float *want = (float *)malloc(TPC * sizeof(float)), *got = (float *)malloc(TPC * sizeof(float));
    float *part = (float *)malloc((size_t)TPSTEPS * TPN * TPC * sizeof(float));
    int ok = noise && want && got && part;
    for (size_t i = 0; ok && i < (size_t)TPSTEPS * TPN * TPC; i++) noise[i] = frand();
    /* Step 1: the group's mapped buffers and each rank's stream, x = 1,
     * counters and errors zeroed, as cu_tp_create leaves them. */
    const size_t hb = (size_t)2 * TPN * TPC * sizeof(float),
                 fb = (size_t)TPN * 32 * sizeof(unsigned);
    ok = ok &&
         cudaHostAlloc(&hbuf_h, hb, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
         cudaHostAlloc(&flags_h, fb, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
         cudaHostGetDevicePointer((void **)&hbuf_d, hbuf_h, 0) == cudaSuccess &&
         cudaHostGetDevicePointer((void **)&flags_d, flags_h, 0) == cudaSuccess;
    if (ok) {
        memset(hbuf_h, 0, hb);
        memset(flags_h, 0, fb);
    }
    ok = ok && cu_tp_kernels_load() == 0;   /* as cu_tp_create */
    for (int i = 0; ok && i < TPC; i++) want[i] = 1.0f;
    for (int r = 0; ok && r < TPN; r++) {
        ok = cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking) == cudaSuccess &&
             (x_d[r] = (float *)dev_copy(want, TPC * sizeof(float))) != NULL &&
             (part_d[r] = (float *)dev_copy(NULL, (size_t)TPSTEPS * TPC * sizeof(float))) != NULL &&
             (counter_d[r] = (unsigned *)dev_copy(NULL, 16)) != NULL &&
             (err_d[r] = (int *)dev_copy(NULL, 16)) != NULL &&
             cudaMemset(counter_d[r], 0, 16) == cudaSuccess &&
             cudaMemset(err_d[r], 0, 16) == cudaSuccess;
    }
    TEST_ASSERT(ok, "all-reduce: buffers and 3 streams");
    if (!ok) goto done;
    /* Step 2: the expected x on the host, each sync point's sum in rank
     * order (s from 0, then x + s), as the reduce kernel adds. */
    for (int k = 0; k < TPSTEPS; k++)
        for (int i = 0; i < TPC; i++) {
            float s = 0.0f;
            for (int r = 0; r < TPN; r++) {
                float v = tp_partial(r, i, k, noise);
                part[((size_t)r * TPSTEPS + (size_t)k) * TPC + (size_t)i] = v;
                s += v;
            }
            want[i] = want[i] + s;
        }
    for (int r = 0; ok && r < TPN; r++)
        ok = cudaMemcpy(part_d[r], part + (size_t)r * TPSTEPS * TPC,
                        (size_t)TPSTEPS * TPC * sizeof(float),
                        cudaMemcpyHostToDevice) == cudaSuccess;
    /* Step 3: every rank queues the all-reduce of its partial for each
     * sync point, the last rank first (cu_tp_begin's order), with a 10 s
     * budget; the streams run at once. */
    const long long budget = 10LL * 1000000000LL;
    for (int k = 0; k < TPSTEPS && ok; k++)
        for (int r = TPN - 1; r >= 0 && ok; r--)
            ok = cu_tp_allreduce((void *)st[r], x_d[r], part_d[r] + (size_t)k * TPC, hbuf_d,
                                 flags_d, counter_d[r], err_d[r], r, TPN, TPC, budget) == 0;
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    TEST_ASSERT(ok, "all-reduce: 3 sync points of 3 ranks ran");
    /* Step 4: every rank's x has the host's bits, and no wait gave up. */
    int same = ok, errs = 0;
    for (int r = 0; ok && r < TPN; r++) {
        int e = 0;
        ok = cudaMemcpy(got, x_d[r], TPC * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(&e, err_d[r], sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
        errs |= e;
        int diff = 0;
        for (int i = 0; ok && i < TPC; i++) diff += memcmp(&got[i], &want[i], sizeof(float)) != 0;
        if (diff)
            printf("  all-reduce: rank %d differs from the rank-order sum at %d of %d floats\n", r,
                   diff, TPC);
        same &= ok && diff == 0;
    }
    printf("  all-reduce: 3 ranks, 3 sync points of %d floats: every rank has the rank-order sum's "
           "bits: %s\n",
           TPC, same ? "yes" : "no");
    TEST_ASSERT(same, "all-reduce: every rank's x is x + the rank-order sum, bit for bit");
    TEST_ASSERT(ok && errs == 0, "all-reduce: no wait ran past its budget");
done:
    for (int r = 0; r < TPN; r++) {
        cudaFree(x_d[r]); cudaFree(part_d[r]); cudaFree(counter_d[r]); cudaFree(err_d[r]);
        if (st[r]) cudaStreamDestroy(st[r]);
    }
    cudaFreeHost(hbuf_h);
    cudaFreeHost(flags_h);
    free(noise); free(want); free(got); free(part);
}

static void attn_parts(unsigned mask) {
    /* hd, nq, nk; 512 wide with 8 query heads a KV head is Gemma 4 31B's global layers. */
    static const int shapes[][3] = { { 64, 8, 2 }, { 128, 4, 2 }, { 256, 4, 1 }, { 512, 8, 1 },
                                     { 512, 2, 2 } };
    static const int runs[][2] = { { 0, 64 }, { 37, 50 }, { 100, 130 }, { 0, 5 } };    /* p0, rows */
    for (int q8 = 0; q8 < 2; q8++)
        for (size_t s = 0; s < sizeof(shapes) / sizeof(*shapes); s++) {
            AttnCase c;
            memset(&c, 0, sizeof(c));
            int ok = attn_case_init(&c, shapes[s][0], shapes[s][1], shapes[s][2], q8) == 0;
            TEST_ASSERT(ok, q8 ? "8-bit attention cache on the device"
                               : "attention cache on the device");
            for (size_t r = 0; ok && r < sizeof(runs) / sizeof(*runs); r++)
                attn_run(&c, runs[r][0], runs[r][1], mask, NULL);
            /* Row 5-09: a window of 90 (row 100 reads from 11, a tile boundary of neither
             * kernel; later chunks of the split lie wholly inside it, the first ones before)
             * and a sink per head. */
            static const float sinks[8] = { 0.5f, -1.0f, 2.0f, 0.0f, 1.5f, -0.5f, 3.0f, 1.0f };
            const AttnOpt wo = { 90, sinks };
            if (ok) attn_run(&c, 100, 130, mask, &wo);
            attn_case_free(&c);
        }
}

/* ── Part 5: the GEMV on f32 activations ───────────────────────────────── */

enum { FD = 201 };   /* weight rows: odd, so warps of 2 and 4 weight rows end part-filled */

static void put_half(unsigned char *p, float f) {
    uint16_t h = dv_float_to_half(f);
    memcpy(p, &h, 2);
}

/* A K-quant matrix [FD][GN] as GGUF blocks (bs bytes each) of random
 * bytes, then its f16 fields set to small scales (Q4_K: d and dmin at
 * bytes 0 and 2; Q6_K: d at byte 208); wf gets the dequantized values. */
/* Random K-quant blocks for [FD][GN] in GGUF's layout and their dequantized
 * values in wf: q4 1 Q4_K, 0 Q6_K, 5 Q5_K (Q4_K's header and scales). */
static unsigned char *kq_make(int q4, float *wf) {
    const size_t e = (size_t)FD * GN, nb = e / 256, bs = q4 == 5 ? 176 : q4 ? 144 : 210;
    unsigned char *g = (unsigned char *)malloc(nb * bs);
    if (!g) return NULL;
    for (size_t i = 0; i < nb * bs; i++) g[i] = (unsigned char)(int)((frand() + 1.0f) * 127.5f);
    for (size_t b = 0; b < nb; b++) {
        unsigned char *blk = g + b * bs;
        put_half(blk + (q4 ? 0 : 208), 0.002f + 0.001f * frand());
        if (q4) put_half(blk + 2, 0.001f + 0.0005f * frand());
    }
    if (q4 == 5) gguf_dequant_q5_k(wf, g, e);
    else if (q4) gguf_dequant_q4_k(wf, g, e);
    else gguf_dequant_q6_k(wf, g, e);
    return g;
}

/* Weights [FD][GN] of type wt in the module's device layout (cu_model.c's
 * upload_plain) into *dev, their dequantized values into wf. 0 or -1. */
static int fw_make(int wt, void **dev, float *wf) {
    const size_t e = (size_t)FD * GN, nb = e / 256;
    size_t bytes;
    unsigned char *h;
    if (wt == CU_WT_F16) {
        bytes = e * 2;
        h = (unsigned char *)malloc(bytes);
        for (size_t i = 0; h && i < e; i++) {
            put_half(h + i * 2, 0.05f * frand());
            uint16_t v;
            memcpy(&v, h + i * 2, 2);
            wf[i] = half_bits_to_float(v);
        }
    } else if (wt == CU_WT_Q8_0) {
        bytes = e + e / 32 * 2;
        h = (unsigned char *)malloc(bytes);
        for (size_t b = 0; h && b < e / 32; b++) {
            float s = 0.002f + 0.001f * frand();
            put_half(h + e + b * 2, s);
            s = half_bits_to_float(dv_float_to_half(s));
            for (size_t i = b * 32; i < b * 32 + 32; i++) {
                h[i] = (unsigned char)(int8_t)(int)(frand() * 127.0f);
                wf[i] = (float)(int8_t)h[i] * s;
            }
        }
    } else if (wt == CU_WT_Q4_0 || wt == CU_WT_Q5_0) {
        /* Device layout: nibbles [FD][GN / 2], (Q5_0: the fifth bits u32 a
         * block,) then F16 scales. */
        const int q5 = wt == CU_WT_Q5_0;
        const size_t nb = e / 32;
        bytes = e / 2 + nb * (q5 ? 6 : 2);
        h = (unsigned char *)malloc(bytes);
        for (size_t b = 0; h && b < nb; b++) {
            float s = 0.002f + 0.001f * frand();
            put_half(h + e / 2 + (q5 ? nb * 4 : 0) + b * 2, s);
            s = half_bits_to_float(dv_float_to_half(s));
            uint32_t qh = 0;
            for (int k = 0; q5 && k < 32; k++) qh |= (uint32_t)(frand() > 0.0f) << k;
            if (q5) memcpy(h + e / 2 + b * 4, &qh, 4);
            const int off = q5 ? 16 : 8;
            for (int i = 0; i < 16; i++) {
                unsigned char q = (unsigned char)(int)((frand() + 1.0f) * 127.5f);
                h[b * 16 + i] = q;
                int lo = (q & 15) | (int)(((qh >> i) & 1u) << 4);
                int hi = (q >> 4) | (int)(((qh >> (i + 16)) & 1u) << 4);
                wf[b * 32 + i] = (float)(lo - off) * s;
                wf[b * 32 + 16 + i] = (float)(hi - off) * s;
            }
        }
    } else if (wt == CU_WT_Q4K || wt == CU_WT_Q5K) {
        bytes = nb * (wt == CU_WT_Q5K ? 176 : 144);
        h = kq_make(wt == CU_WT_Q5K ? 5 : 1, wf);
    } else {   /* Q6_K: 192 bytes of codes a block, then 16 scales and an f32 d a block */
        bytes = nb * 212;
        unsigned char *g = kq_make(0, wf);
        h = g ? (unsigned char *)malloc(bytes) : NULL;
        for (size_t i = 0; h && i < nb; i++) {
            const unsigned char *b = g + i * 210;
            memcpy(h + i * 192, b, 192);
            memcpy(h + nb * 192 + i * 20, b + 192, 16);
            uint16_t f16;
            memcpy(&f16, b + 208, 2);
            float f = half_bits_to_float(f16);
            memcpy(h + nb * 192 + i * 20 + 16, &f, 4);
        }
        free(g);
    }
    *dev = h ? dev_copy(h, bytes) : NULL;
    free(h);
    return *dev ? 0 : -1;
}

static int fgemv(const void *w_d, int wt, const float *x_d, float *out_d, float *out, int rows,
                 int acc) {
    if (cu_gemv(NULL, w_d, wt, x_d, out_d, GN, FD, rows, acc) != 0) return -1;
    return cudaMemcpy(out, out_d, (size_t)rows * FD * 4, cudaMemcpyDeviceToHost) == cudaSuccess
               ? 0 : -1;
}

/* One weight type: the one-row baseline against the double reference,
 * every row count against the baseline's bits, and acc. */
static void fgemv_type(int wt, const char *name, const float *x, const float *x_d, float *out_d,
                       float *wf, float *one, float *out) {
    void *w_d = NULL;
    int ok = fw_make(wt, &w_d, wf) == 0;
    for (int k = 0; ok && k < GR; k++)
        ok = fgemv(w_d, wt, x_d + (size_t)k * GN, out_d, one + (size_t)k * FD, 1, 0) == 0;
    TEST_ASSERT(ok, "f32 GEMV: weights on the device and the one-row baseline");
    if (!ok) { cudaFree(w_d); return; }
    double worst = 0, ref[FD];
    for (int k = 0; k < GR; k++) {
        for (int j = 0; j < FD; j++) {
            double s = 0;
            for (int i = 0; i < GN; i++)
                s += (double)wf[(size_t)j * GN + i] * x[(size_t)k * GN + i];
            ref[j] = s;
        }
        double e = rel_l2(one + (size_t)k * FD, ref, FD);
        if (e > worst) worst = e;
    }
    int same = 0, total = 0;
    for (int r = 1; r <= GR; r++) {
        TEST_ASSERT(fgemv(w_d, wt, x_d, out_d, out, r, 0) == 0, "f32 GEMV step");
        for (int k = 0; k < r; k++, total++)
            same += memcmp(out + (size_t)k * FD, one + (size_t)k * FD, FD * 4) == 0;
    }
    /* acc: out = out + W x, from the baseline itself (exactly 2x). */
    int acc = cudaMemcpy(out_d, one, (size_t)GR * FD * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              fgemv(w_d, wt, x_d, out_d, out, GR, 1) == 0;
    for (size_t i = 0; acc && i < (size_t)GR * FD; i++) acc = out[i] == one[i] + one[i];
    printf("  %s GEMV on f32 activations: one row vs the double reference %.2e; 1..16 rows: "
           "%d/%d rows bit-identical to one row\n", name, worst, same, total);
    TEST_ASSERT(worst < 1e-5, "f32 GEMV matches the double reference");
    TEST_ASSERT(same == total, "f32 GEMV: the one-row bits at every row count");
    TEST_ASSERT(acc, "f32 GEMV adds into out (acc)");
    cudaFree(w_d);
}

/* Fills a result buffer before the launch that is tested: a row's right
 * bits are the same at every row count and in every form, so a row that
 * launch leaves unwritten would pass on an earlier one's. The reference
 * gets other bytes, or two unwritten rows would be equal. */
enum { POISON_OUT = 0xff, POISON_REF = 0x7f };
static int poison(float *p, int byte, size_t floats) {
    return cudaMemset(p, byte, floats * sizeof(float)) == cudaSuccess;
}

/* Q4_K, Q5_K or Q6_K weights on 8-bit activations in blocks of 32
 * (cu_quant_q8, cu_gemv_kq8): the quantizer against round_q8, one row
 * against a double reference on the dequantized weights and round_q8's
 * activations, every row count against the one-row bits, and acc. The
 * weights are fw_make's blocks as [d][n], d * n = FD * GN; x is [GR][n]. */
static void kq8_type(int wt, const char *name, int n, int d, const float *x, const float *x_d,
                     float *out_d, float *wf, float *one, float *out) {
    const int nb = n / 32;
    const size_t xqb = CU_Q8_BYTES(GR, n);
    void *w_d = NULL, *xq_d = dev_copy(NULL, xqb);
    int8_t *xq = (int8_t *)malloc(xqb), *cpu = (int8_t *)malloc(xqb);
    int ok = xq_d && xq && cpu && fw_make(wt, &w_d, wf) == 0 &&
             cu_quant_q8(NULL, x_d, xq_d, n, GR) == 0 &&
             cudaMemcpy(xq, xq_d, xqb, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int k = 0; ok && k < GR; k++)
        ok = cu_quant_q8(NULL, x_d + (size_t)k * n, xq_d, n, 1) == 0 &&
             cu_gemv_kq8(NULL, w_d, wt, xq_d, out_d, n, d, 1, 0, CU_KQ8_WIDE) == 0 &&
             cudaMemcpy(one + (size_t)k * d, out_d, (size_t)d * 4, cudaMemcpyDeviceToHost) ==
                 cudaSuccess;
    TEST_ASSERT(ok, "8-bit K-quant GEMV: weights, activations and the one-row baseline");
    if (!ok) { cudaFree(w_d); cudaFree(xq_d); free(xq); free(cpu); return; }
    const float *xs = (const float *)(const void *)(cpu + (size_t)GR * n);
    round_rows(x, GR, n, cpu);
    const int qsame = memcmp(xq, cpu, xqb) == 0;
    double worst = 0, ref[FD];   /* d <= FD */
    for (int k = 0; k < GR; k++) {
        for (int j = 0; j < d; j++) {
            double s = 0;
            for (int i = 0; i < n; i++)
                s += (double)wf[(size_t)j * n + i] * cpu[(size_t)k * n + i] * xs[k * nb + i / 32];
            ref[j] = s;
        }
        double e = rel_l2(one + (size_t)k * d, ref, d);
        if (e > worst) worst = e;
    }
    int same = 0, total = 0, acc = 1;
    for (int c = 0; c < CU_KQ8_FORMS * GR; c++) {
        const int f = c / GR, r = c % GR + 1;
        TEST_ASSERT(cu_quant_q8(NULL, x_d, xq_d, n, r) == 0 &&
                    poison(out_d, POISON_OUT, (size_t)r * d) &&
                    cu_gemv_kq8(NULL, w_d, wt, xq_d, out_d, n, d, r, 0, f) == 0 &&
                    cudaMemcpy(out, out_d, (size_t)r * d * 4, cudaMemcpyDeviceToHost) ==
                        cudaSuccess,
                    "8-bit K-quant GEMV step");
        for (int k = 0; k < r; k++, total++)
            same += memcmp(out + (size_t)k * d, one + (size_t)k * d, (size_t)d * 4) == 0;
    }
    for (int f = 0; f < CU_KQ8_FORMS; f++) {
        acc = acc &&
              cudaMemcpy(out_d, one, (size_t)GR * d * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cu_gemv_kq8(NULL, w_d, wt, xq_d, out_d, n, d, GR, 1, f) == 0 &&
              cudaMemcpy(out, out_d, (size_t)GR * d * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (size_t i = 0; acc && i < (size_t)GR * d; i++) acc = out[i] == one[i] + one[i];
    }
    printf("  %s GEMV on 8-bit activations, %d wide: codes %s round_q8's; one row vs the double "
           "reference %.2e; 1..16 rows in each form: %d/%d rows bit-identical to one row\n",
           name, n,
           qsame ? "equal" : "differ from", worst, same, total);
    TEST_ASSERT(qsame, "cu_quant_q8: the codes and scales of the reference, one scale per 32");
    TEST_ASSERT(worst < 1e-5, "8-bit K-quant GEMV matches the double reference");
    TEST_ASSERT(same == total,
                "8-bit K-quant GEMV: the one-row bits at every row count in every form");
    TEST_ASSERT(acc, "8-bit K-quant GEMV adds into out (acc)");
    cudaFree(w_d); cudaFree(xq_d);
    free(xq); free(cpu);
}

/* cu_moe_gemv_kq8 (row 5-240): QE experts of [FD][GN] of type wt, 1..GR
 * rows of QK distinct picks each, grouped by cu_moe_sort. Gather (gate and
 * up: entry i reads row er[i] / QK) and scatter (down: entry i reads row i
 * and writes row er[i]): every entry has the bits cu_gemv_kq8 gives its
 * row on its expert's weights. */
static void moe_kq8_type(int wt, const char *name, float *wf, int n) {
    enum { QE = 5, QK = 3, QE_ROWS = GR * QK };
    const size_t bs = wt == CU_WT_Q4K ? 144 : wt == CU_WT_Q5K ? 176 : 212;
    const size_t one = (size_t)FD * n / 256 * bs;
    const size_t stride = (one + 255) / 256 * 256, xqb = CU_Q8_BYTES(QE_ROWS, n);
    unsigned char *w_d = (unsigned char *)dev_copy(NULL, stride * QE);
    float *x = (float *)malloc((size_t)QE_ROWS * n * 4), *x_d = NULL;
    float *a = (float *)malloc((size_t)QE_ROWS * FD * 4);
    float *b = (float *)malloc((size_t)QE_ROWS * FD * 4);
    float *o_d = (float *)dev_copy(NULL, (size_t)QE_ROWS * FD * 4);
    float *ref_d = (float *)dev_copy(NULL, (size_t)QE_ROWS * FD * 4);
    void *xq_d = dev_copy(NULL, xqb);
    int *pick_d = (int *)dev_copy(NULL, QE_ROWS * 4), *eid_d = (int *)dev_copy(NULL, QE_ROWS * 4);
    int *er_d = (int *)dev_copy(NULL, QE_ROWS * 4), *ofs_d = (int *)dev_copy(NULL, (QE + 1) * 4);
    int ok = w_d && x && a && b && o_d && ref_d && xq_d && pick_d && eid_d && er_d && ofs_d;
    /* The first FD * n / 256 blocks of an [FD][GN] matrix: one piece, or on Q6_K the codes
     * and, past all of that matrix's codes, the scales. */
    const size_t nb = (size_t)FD * n / 256, codes = wt == CU_WT_Q6K ? nb * 192 : one;
    for (int e = 0; ok && e < QE; e++) {
        unsigned char *we = NULL;
        ok = fw_make(wt, (void **)&we, wf) == 0 &&
             cudaMemcpy(w_d + e * stride, we, codes, cudaMemcpyDeviceToDevice) == cudaSuccess &&
             (codes == one ||
              cudaMemcpy(w_d + e * stride + codes, we + (size_t)FD * GN / 256 * 192, one - codes,
                         cudaMemcpyDeviceToDevice) == cudaSuccess);
        cudaFree(we);
    }
    for (int i = 0; ok && i < QE_ROWS * n; i++) x[i] = frand();
    x_d = ok ? (float *)dev_copy(x, (size_t)QE_ROWS * n * 4) : NULL;
    ok = ok && x_d;
    TEST_ASSERT(ok, "8-bit expert GEMV: experts, activations and buffers");
    int same[2] = { 0, 0 }, total = 0;
    for (int c = 0; ok && c < CU_KQ8_FORMS * GR; c++) {
        const int f = c / GR, r = c % GR + 1;
        const int E = r * QK;
        int pick[QE_ROWS], eid[QE_ROWS], er[QE_ROWS];
        for (int i = 0; i < r; i++)   /* QK distinct experts, a row-dependent start and step */
            for (int c = 0; c < QK; c++) pick[i * QK + c] = (i * 7 + r + c * (1 + i % 2)) % QE;
        ok = cudaMemcpy(pick_d, pick, (size_t)E * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cu_moe_sort(NULL, pick_d, eid_d, er_d, ofs_d, E, QE) == 0 &&
             cudaMemcpy(eid, eid_d, (size_t)E * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(er, er_d, (size_t)E * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        /* Gather from r rows, then scatter from E rows. */
        for (int sc = 0; ok && sc < 2; sc++) {
            const int nx = sc ? E : r;
            ok = cu_quant_q8(NULL, x_d, xq_d, n, nx) == 0 &&
                 poison(o_d, POISON_OUT, (size_t)E * FD) &&
                 cu_moe_gemv_kq8(NULL, w_d, stride, wt, xq_d, o_d, eid_d, ofs_d, er_d, n, FD,
                                 QK, E, nx, !sc, sc, f) == 0 &&
                 cudaMemcpy(a, o_d, (size_t)E * FD * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            int good = ok;
            for (int e = 0; ok && e < QE; e++) {
                ok = poison(ref_d, POISON_REF, (size_t)nx * FD) &&
                     cu_gemv_kq8(NULL, w_d + e * stride, wt, xq_d, ref_d, n, FD, nx, 0,
                                 CU_KQ8_WIDE) == 0 &&
                     cudaMemcpy(b, ref_d, (size_t)nx * FD * 4, cudaMemcpyDeviceToHost) ==
                         cudaSuccess;
                for (int i = 0; ok && i < E; i++) {
                    if (eid[i] != e) continue;
                    const int in = sc ? i : er[i] / QK, out = sc ? er[i] : i;
                    good = good && memcmp(a + (size_t)out * FD, b + (size_t)in * FD, FD * 4) == 0;
                }
            }
            same[sc] += ok && good;
        }
        total++;
    }
    printf("  %s experts on 8-bit activations (%d of %dx%d, top %d): 1..%d rows, gather %d/%d and "
           "scatter %d/%d steps with cu_gemv_kq8's bits\n", name, QE, FD, n, QK, GR, same[0],
           total, same[1], total);
    TEST_ASSERT(ok, "8-bit expert GEMV steps");
    TEST_ASSERT(same[0] == GR * CU_KQ8_FORMS,
                "8-bit expert GEMV, gather: each entry has cu_gemv_kq8's bits");
    TEST_ASSERT(same[1] == GR * CU_KQ8_FORMS,
                "8-bit expert GEMV, scatter: each entry has cu_gemv_kq8's bits");
    cudaFree(w_d); cudaFree(x_d); cudaFree(o_d); cudaFree(ref_d); cudaFree(xq_d);
    cudaFree(pick_d); cudaFree(eid_d); cudaFree(er_d); cudaFree(ofs_d);
    free(x); free(a); free(b);
}

/* cu_gemv_kq8_segs: Q4_K, Q6_K and Q4_K weights of FD, FD - 64 and 33
 * rows (each a prefix of its weight) in one launch, at 1..GR rows: every
 * output with the bits of cu_gemv_kq8's on its own weight. */
static void kq8_segs(const float *x_d, float *wf) {
    enum { S = 3 };
    const int wt[S] = { CU_WT_Q4K, CU_WT_Q6K, CU_WT_Q4K }, d[S] = { FD, FD - 64, 33 };
    void *w_d[S] = { NULL, NULL, NULL };
    float *o_d[S], *ref_d = (float *)dev_copy(NULL, (size_t)GR * FD * 4);
    void *xq_d = dev_copy(NULL, CU_Q8_BYTES(GR, GN));
    float *a = (float *)malloc((size_t)GR * FD * 4), *b = (float *)malloc((size_t)GR * FD * 4);
    int ok = ref_d && xq_d && a && b;
    for (int s = 0; s < S; s++) {
        o_d[s] = (float *)dev_copy(NULL, (size_t)GR * FD * 4);
        ok = ok && o_d[s] && fw_make(wt[s], &w_d[s], wf) == 0;
    }
    TEST_ASSERT(ok, "fused 8-bit K-quant GEMV: buffers and weights");
    int same = 0, total = 0;
    for (int c = 0; ok && c < CU_KQ8_FORMS * GR; c++) {
        const int f = c / GR, r = c % GR + 1;
        ok = cu_quant_q8(NULL, x_d, xq_d, GN, r) == 0;
        for (int s = 0; s < S; s++) ok = ok && poison(o_d[s], POISON_OUT, (size_t)r * d[s]);
        ok = ok &&
             cu_gemv_kq8_segs(NULL, (const void *const *)w_d, wt, xq_d, o_d, GN, d, S, r, f) == 0;
        for (int s = 0; ok && s < S; s++) {
            ok = poison(ref_d, POISON_REF, (size_t)r * d[s]) &&
                 cu_gemv_kq8(NULL, w_d[s], wt[s], xq_d, ref_d, GN, d[s], r, 0, CU_KQ8_WIDE) == 0 &&
                 cudaMemcpy(a, o_d[s], (size_t)r * d[s] * 4, cudaMemcpyDeviceToHost) ==
                     cudaSuccess &&
                 cudaMemcpy(b, ref_d, (size_t)r * d[s] * 4, cudaMemcpyDeviceToHost) ==
                     cudaSuccess;
            same += ok && memcmp(a, b, (size_t)r * d[s] * 4) == 0;
            total++;
        }
    }
    printf("  fused 8-bit K-quant GEMV (Q4_K, Q6_K, Q4_K of %d, %d, %d rows): 1..%d rows, "
           "%d/%d outputs bit-identical to their own launches\n", d[0], d[1], d[2], GR, same,
           total);
    TEST_ASSERT(ok, "fused 8-bit K-quant GEMV steps");
    TEST_ASSERT(same == S * GR * CU_KQ8_FORMS,
                "fused 8-bit K-quant GEMV: each output, its own launch's bits");
    for (int s = 0; s < S; s++) { cudaFree(w_d[s]); cudaFree(o_d[s]); }
    cudaFree(ref_d); cudaFree(xq_d);
    free(a); free(b);
}

/* The form a device's K-quant GEMVs take, by its compute capability: narrow
 * on 8.6, where it was measured faster, wide on every other; on HIP, whose
 * major is a gfx generation, wide whatever it reads. */
static void kq8_form_lookup(void) {
    static const int cc[] = { 70, 75, 80, 86, 87, 89, 90, 100, 120 };
    int ok = 1;
    for (size_t i = 0; i < sizeof(cc) / sizeof(*cc); i++)
        ok &= cu_kq8_form(cc[i]) ==
              (CU_TENSOR_CORES && cc[i] == 86 ? CU_KQ8_NARROW : CU_KQ8_WIDE);
    TEST_ASSERT(ok, "cu_kq8_form: narrow on compute 8.6 alone");
    TEST_ASSERT(cu_kq8_rows(CU_KQ8_NARROW, 4096) == 8 && cu_kq8_rows(CU_KQ8_NARROW, 7936) == 8 &&
                    cu_kq8_rows(CU_KQ8_NARROW, 8192) == CU_GEMV_MAX_ROWS &&
                    cu_kq8_rows(CU_KQ8_WIDE, 4096) == CU_GEMV_MAX_ROWS,
                "cu_kq8_rows: launches of 8 in the narrow form under 8192 columns alone");
}

static void fgemv_parts(void) {
    /* WN is 15 super-blocks: the 8-bit K-quant GEMV's second pass over a row, part-filled.
     * VN, 67 of them, is past the width at which the narrow form launches 16 rows at once. */
    enum { WN = 3 * GN, WD = FD / 3, VN = 67 * 256, VD = FD * GN / VN };
    float *wf = (float *)malloc((size_t)FD * GN * 4), *x = (float *)malloc((size_t)GR * VN * 4);
    float *one = (float *)malloc((size_t)GR * FD * 4), *out = (float *)malloc((size_t)GR * FD * 4);
    for (size_t i = 0; x && i < (size_t)GR * VN; i++) x[i] = frand() * (1.0f + (float)(i % 7));
    float *x_d = x ? (float *)dev_copy(x, (size_t)GR * VN * 4) : NULL;
    float *out_d = (float *)dev_copy(NULL, (size_t)GR * FD * 4);
    int ok = wf && x && one && out && x_d && out_d;
    TEST_ASSERT(ok, "f32 GEMV buffers");
    if (ok) {
        fgemv_type(CU_WT_F16, "F16", x, x_d, out_d, wf, one, out);
        fgemv_type(CU_WT_Q8_0, "Q8_0", x, x_d, out_d, wf, one, out);
        fgemv_type(CU_WT_Q4K, "Q4_K", x, x_d, out_d, wf, one, out);
        fgemv_type(CU_WT_Q6K, "Q6_K", x, x_d, out_d, wf, one, out);
        fgemv_type(CU_WT_Q5K, "Q5_K", x, x_d, out_d, wf, one, out);
        fgemv_type(CU_WT_Q4_0, "Q4_0", x, x_d, out_d, wf, one, out);
        fgemv_type(CU_WT_Q5_0, "Q5_0", x, x_d, out_d, wf, one, out);
        kq8_type(CU_WT_Q4K, "Q4_K", GN, FD, x, x_d, out_d, wf, one, out);
        kq8_type(CU_WT_Q6K, "Q6_K", GN, FD, x, x_d, out_d, wf, one, out);
        kq8_type(CU_WT_Q5K, "Q5_K", GN, FD, x, x_d, out_d, wf, one, out);
        kq8_type(CU_WT_Q4K, "Q4_K", WN, WD, x, x_d, out_d, wf, one, out);
        kq8_type(CU_WT_Q6K, "Q6_K", WN, WD, x, x_d, out_d, wf, one, out);
        kq8_type(CU_WT_Q4K, "Q4_K", VN, VD, x, x_d, out_d, wf, one, out);
        kq8_type(CU_WT_Q5K, "Q5_K", VN, VD, x, x_d, out_d, wf, one, out);
        kq8_type(CU_WT_Q6K, "Q6_K", VN, VD, x, x_d, out_d, wf, one, out);
        kq8_segs(x_d, wf);
        moe_kq8_type(CU_WT_Q4K, "Q4_K", wf, GN);
        moe_kq8_type(CU_WT_Q6K, "Q6_K", wf, GN);
        moe_kq8_type(CU_WT_Q5K, "Q5_K", wf, GN);
        /* Rows of 1 to 4 super-blocks (an expert's down projection: 512 wide on Qwen4), which
         * take several weight rows a warp (row 5-301). */
        moe_kq8_type(CU_WT_Q4K, "Q4_K", wf, 256);
        moe_kq8_type(CU_WT_Q4K, "Q4_K", wf, 512);
        moe_kq8_type(CU_WT_Q5K, "Q5_K", wf, 768);
        moe_kq8_type(CU_WT_Q4K, "Q4_K", wf, 1024);
        moe_kq8_type(CU_WT_Q6K, "Q6_K", wf, 512);
        moe_kq8_type(CU_WT_Q6K, "Q6_K", wf, 768);
    }
    cudaFree(x_d); cudaFree(out_d);
    free(wf); free(x); free(one); free(out);
}

/* ── Part 6: the fused K-quant GEMM (cu_kq_gemm) ──────────────────────────── */

enum { KR = CU_KQ_MAX_ROWS };

/* One weight type: rows 1..KR against the one-row bits, acc, and one
 * step's rows against a double reference on the F16-rounded weights and
 * activations (what the tensor cores multiply). */
static void kq_type(int wt, const char *name, const uint16_t *xh, const void *xh_d, float *out_d,
                    float *wf, float *one, float *out) {
    void *w_d = NULL;
    int ok = fw_make(wt, &w_d, wf) == 0;
    for (int k = 0; ok && k < KR; k++)
        ok = cu_kq_gemm(NULL, w_d, wt, (const uint16_t *)xh_d + (size_t)k * GN, out_d, GN, FD, 1,
                        0) == 0 &&
             cudaMemcpy(one + (size_t)k * FD, out_d, FD * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    TEST_ASSERT(ok, "K-quant GEMM: weights on the device and the one-row baseline");
    if (!ok) { cudaFree(w_d); return; }
    double worst = 0, ref[FD];
    for (int k = 0; k < KR; k++) {
        for (int j = 0; j < FD; j++) {
            double s = 0;
            for (int i = 0; i < GN; i++) {
                float wh = half_bits_to_float(dv_float_to_half(wf[(size_t)j * GN + i]));
                s += (double)wh * half_bits_to_float(xh[(size_t)k * GN + i]);
            }
            ref[j] = s;
        }
        double e = rel_l2(one + (size_t)k * FD, ref, FD);
        if (e > worst) worst = e;
    }
    int same = 0, total = 0;
    for (int r = 1; r <= KR; r++) {
        int st = cu_kq_gemm(NULL, w_d, wt, xh_d, out_d, GN, FD, r, 0) == 0 &&
                 cudaMemcpy(out, out_d, (size_t)r * FD * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        TEST_ASSERT(st, "K-quant GEMM step");
        for (int k = 0; k < r; k++, total++)
            same += memcmp(out + (size_t)k * FD, one + (size_t)k * FD, FD * 4) == 0;
    }
    int acc = cudaMemcpy(out_d, one, (size_t)KR * FD * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cu_kq_gemm(NULL, w_d, wt, xh_d, out_d, GN, FD, KR, 1) == 0 &&
              cudaMemcpy(out, out_d, (size_t)KR * FD * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (size_t i = 0; acc && i < (size_t)KR * FD; i++) acc = out[i] == one[i] + one[i];
    printf("  %s K-quant GEMM: one row vs the double reference %.2e; 1..%d rows: %d/%d rows "
           "bit-identical to one row\n", name, worst, KR, same, total);
    TEST_ASSERT(worst < 1e-5, "K-quant GEMM matches the double reference");
    TEST_ASSERT(same == total, "K-quant GEMM: the one-row bits at every row count");
    TEST_ASSERT(acc, "K-quant GEMM adds into out (acc)");
    TEST_ASSERT(cu_kq_gemm(NULL, w_d, wt, xh_d, out_d, GN, FD, KR + 1, 0) == -1,
                "K-quant GEMM refuses more than CU_KQ_MAX_ROWS rows");
    cudaFree(w_d);
}

static void kq_parts(void) {
    if (!cu_kq_gemm_usable()) {
        printf("  (no K-quant tensor-core GEMM on this device) skipped\n");
        return;
    }
    float *wf = (float *)malloc((size_t)FD * GN * 4);
    float *one = (float *)malloc((size_t)KR * FD * 4), *out = (float *)malloc((size_t)KR * FD * 4);
    uint16_t *xh = (uint16_t *)malloc((size_t)KR * GN * 2);
    for (size_t i = 0; xh && i < (size_t)KR * GN; i++)
        xh[i] = dv_float_to_half(frand() * (1.0f + (float)(i % 7)));
    void *xh_d = xh ? dev_copy(xh, (size_t)KR * GN * 2) : NULL;
    float *out_d = (float *)dev_copy(NULL, (size_t)(KR + 1) * FD * 4);
    int ok = wf && one && out && xh && xh_d && out_d;
    TEST_ASSERT(ok, "K-quant GEMM buffers");
    if (ok) {
        kq_type(CU_WT_Q4K, "Q4_K", xh, xh_d, out_d, wf, one, out);
        kq_type(CU_WT_Q6K, "Q6_K", xh, xh_d, out_d, wf, one, out);
        kq_type(CU_WT_Q5K, "Q5_K", xh, xh_d, out_d, wf, one, out);
        kq_type(CU_WT_Q8_0, "Q8_0", xh, xh_d, out_d, wf, one, out);
        kq_type(CU_WT_Q4_0, "Q4_0", xh, xh_d, out_d, wf, one, out);
        kq_type(CU_WT_Q5_0, "Q5_0", xh, xh_d, out_d, wf, one, out);
    }
    cudaFree(xh_d); cudaFree(out_d);
    free(wf); free(one); free(out); free(xh);
}

/* ── Part 7: routed experts (cu_moe_*) ─────────────────────────────────── */

enum { ME = 6, MK = 2, MR = 16, MN = 256, MD = 72 };

/* Rows' picks and weights on the host, as moe_route_kernel (softmax). */
static void route_ref(const float *lg, int rows, int *pick, float *wgt) {
    for (int r = 0; r < rows; r++) {
        const float *L = lg + (size_t)r * ME;
        float mx = -3.402823e38f, z = 0.0f, sum = 0.0f;
        for (int e = 0; e < ME; e++) mx = fmaxf(mx, L[e]);
        for (int e = 0; e < ME; e++) z += expf(L[e] - mx);
        for (int i = 0; i < MK; i++) {
            int best = -1;
            float bv = -3.402823e38f;
            for (int e = 0; e < ME; e++) {
                int taken = 0;
                for (int j = 0; j < i; j++) taken |= pick[r * MK + j] == e;
                float v = expf(L[e] - mx) / z;
                if (!taken && v > bv) { bv = v; best = e; }
            }
            pick[r * MK + i] = best;
            wgt[r * MK + i] = bv;
            sum += bv;
        }
        for (int i = 0; i < MK; i++) wgt[r * MK + i] /= sum;
    }
}

/* rows rows of x [MR][MN] through the device's route, sort and gather
 * GEMV (expert weights [ME] x [MD][MN] Q4_K, F32 logits): out [rows x MK]
 * [MD] by entry, and pick. 0 or -1. */
static int moe_run(const void *w_d, size_t stride, const float *lg_d, const float *x_d, int rows,
                   int *pick_d, float *wgt_d, int *eid_d, int *er_d, int *ofs_d, float *out_d,
                   float *out, int *pick) {
    int E = rows * MK;
    if (cu_moe_route(NULL, lg_d, NULL, NULL, pick_d, wgt_d, rows, ME, MK, 0, 1, 0.0f, NULL, 0,
                     0) != 0 ||
        cu_moe_sort(NULL, pick_d, eid_d, er_d, ofs_d, E, ME) != 0 ||
        cu_moe_gemv(NULL, w_d, stride, CU_WT_Q4K, x_d, out_d, ofs_d, er_d, MN, MD, ME, MK, E, 1,
                    1) != 0)
        return -1;
    return cudaMemcpy(out, out_d, (size_t)E * MD * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                   cudaMemcpy(pick, pick_d, (size_t)E * 4, cudaMemcpyDeviceToHost) == cudaSuccess
               ? 0 : -1;
}

/* cu_moe_gemm_from (row 5-302): decode steps keep K-quant experts on the
 * 8-bit GEMV while their entries average at most CU_MOE_KQ8_ENTRIES an
 * expert, and switch at CU_MOE_GEMM_ROWS otherwise. */
static void moe_gemm_from_parts(void) {
    const int coder = cu_moe_gemm_from(128, 8, 1), qwen4 = cu_moe_gemm_from(256, 8, 1);
    printf("  experts' GEMM from decode rows: 128 experts top 8 %d, 256 top 8 %d, 2 top 2 %d, "
           "F32 activations %d\n", coder, qwen4, cu_moe_gemm_from(2, 2, 1),
           cu_moe_gemm_from(128, 8, 0));
    TEST_ASSERT(coder == 65 && qwen4 == 129,
                "8-bit expert GEMV through 4 entries an expert (Qwen3-Coder, Qwen4 shapes)");
    TEST_ASSERT(cu_moe_gemm_from(2, 2, 1) == CU_MOE_GEMM_ROWS &&
                    cu_moe_gemm_from(128, 8, 0) == CU_MOE_GEMM_ROWS,
                "cu_moe_gemm from CU_MOE_GEMM_ROWS rows for few experts or F32 activations");
}

static void moe_parts(void) {
    const size_t one = (size_t)MD * MN / 256 * 144;
    float *wf = (float *)malloc((size_t)ME * MD * MN * 4);
    float *x = (float *)malloc((size_t)MR * MN * 4), *lg = (float *)malloc((size_t)MR * ME * 4);
    float *out = (float *)malloc((size_t)MR * MK * MD * 4);
    float *all = (float *)malloc((size_t)MR * MK * MD * 4);
    float *wgt = (float *)malloc((size_t)MR * MK * 4);
    int pick[MR * MK], pr[MR * MK];
    unsigned char *wq = (unsigned char *)malloc(one * ME);
    int ok = wf && x && lg && out && all && wgt && wq;
    for (int e = 0; ok && e < ME; e++) {
        unsigned char *g = wq + e * one;
        for (size_t i = 0; i < one; i++) g[i] = (unsigned char)(int)((frand() + 1.0f) * 127.5f);
        for (size_t b = 0; b < one / 144; b++) {
            put_half(g + b * 144, 0.002f + 0.001f * frand());
            put_half(g + b * 144 + 2, 0.001f + 0.0005f * frand());
        }
        gguf_dequant_q4_k(wf + (size_t)e * MD * MN, g, (size_t)MD * MN);
    }
    for (int i = 0; ok && i < MR * MN; i++) x[i] = frand();
    for (int i = 0; ok && i < MR * ME; i++) lg[i] = 2.0f * frand();
    void *w_d = ok ? dev_copy(wq, one * ME) : NULL;
    float *x_d = ok ? (float *)dev_copy(x, (size_t)MR * MN * 4) : NULL;
    float *lg_d = ok ? (float *)dev_copy(lg, (size_t)MR * ME * 4) : NULL;
    float *out_d = (float *)dev_copy(NULL, (size_t)MR * MK * MD * 4);
    float *wgt_d = (float *)dev_copy(NULL, MR * MK * 4);
    int *pick_d = (int *)dev_copy(NULL, MR * MK * 4), *eid_d = (int *)dev_copy(NULL, MR * MK * 4);
    int *er_d = (int *)dev_copy(NULL, MR * MK * 4), *ofs_d = (int *)dev_copy(NULL, (ME + 1) * 4);
    ok = ok && w_d && x_d && lg_d && out_d && wgt_d && pick_d && eid_d && er_d && ofs_d;
    TEST_ASSERT(ok, "expert buffers on the device");
    if (ok) {
        /* All MR rows against the host: the picks, then each entry's row
         * through its expert in double. */
        TEST_ASSERT(moe_run(w_d, one, lg_d, x_d, MR, pick_d, wgt_d, eid_d, er_d, ofs_d, out_d, all,
                            pick) == 0, "expert step");
        float wr[MR * MK];
        route_ref(lg, MR, pr, wr);
        int same_pick = memcmp(pick, pr, sizeof(pick)) == 0;
        double worst = 0;
        for (int i = 0; i < MR * MK; i++) {
            double ref[MD];
            const float *we = wf + (size_t)pr[i] * MD * MN, *xr = x + (size_t)(i / MK) * MN;
            for (int j = 0; j < MD; j++) {
                double s = 0;
                for (int c = 0; c < MN; c++) s += (double)we[(size_t)j * MN + c] * xr[c];
                ref[j] = s;
            }
            double e = rel_l2(all + (size_t)i * MD, ref, MD);
            if (e > worst) worst = e;
        }
        /* Each row count 1..MR: the first rows' entries have the bits of
         * the MR-row step's. */
        int same = 0, total = 0;
        for (int r = 1; r <= MR; r++) {
            TEST_ASSERT(moe_run(w_d, one, lg_d, x_d, r, pick_d, wgt_d, eid_d, er_d, ofs_d, out_d,
                                out, pick) == 0, "expert step");
            for (int i = 0; i < r * MK; i++, total++)
                same += memcmp(out + (size_t)i * MD, all + (size_t)i * MD, MD * 4) == 0;
        }
        printf("  routed experts: picks %s the host's; entries vs the double reference %.2e; "
               "1..%d rows: %d/%d entries bit-identical to the %d-row step\n",
               same_pick ? "equal" : "differ from", worst, MR, same, total, MR);
        TEST_ASSERT(same_pick, "cu_moe_route picks as the host's top-k");
        TEST_ASSERT(worst < 1e-5, "cu_moe_gemv matches the double reference");
        TEST_ASSERT(same == total, "cu_moe_gemv: an entry's bits do not depend on the step's rows");
    }
    /* cu_moe_gemm (row 5-276: several 16-row weight tiles a block, MD = 72
     * ending inside one) gives each entry the bits of cu_kq_gemm on that
     * entry's row and expert alone. */
    if (ok && cu_kq_gemm_usable()) {
        uint16_t *xh = (uint16_t *)malloc((size_t)MR * MN * 2);
        void *xh_d = NULL;
        int st = xh != NULL, same = 0;
        for (int i = 0; st && i < MR * MN; i++) xh[i] = dv_float_to_half(x[i]);
        st = st && (xh_d = dev_copy(xh, (size_t)MR * MN * 2)) != NULL &&
             cu_moe_route(NULL, lg_d, NULL, NULL, pick_d, wgt_d, MR, ME, MK, 0, 1, 0.0f, NULL, 0,
                          0) == 0 &&
             cu_moe_sort(NULL, pick_d, eid_d, er_d, ofs_d, MR * MK, ME) == 0 &&
             cu_moe_gemm(NULL, w_d, one, CU_WT_Q4K, xh_d, out_d, ofs_d, er_d, MN, MD, ME, MK, MR,
                         1, 1) == 0 &&
             cudaMemcpy(all, out_d, (size_t)MR * MK * MD * 4, cudaMemcpyDeviceToHost) ==
                 cudaSuccess &&
             cudaMemcpy(pick, pick_d, sizeof(pick), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int i = 0; st && i < MR * MK; i++) {
            st = cu_kq_gemm(NULL, (const unsigned char *)w_d + (size_t)pick[i] * one, CU_WT_Q4K,
                            (const uint16_t *)xh_d + (size_t)(i / MK) * MN, out_d, MN, MD, 1,
                            0) == 0 &&
                 cudaMemcpy(out, out_d, MD * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            same += st && memcmp(out, all + (size_t)i * MD, MD * 4) == 0;
        }
        printf("  routed experts on tensor cores: %d/%d entries bit-identical to cu_kq_gemm's "
               "row\n", same, MR * MK);
        TEST_ASSERT(st, "cu_moe_gemm and cu_kq_gemm steps");
        TEST_ASSERT(same == MR * MK, "cu_moe_gemm: each entry has cu_kq_gemm's bits");
        cudaFree(xh_d);
        free(xh);
    }
    cudaFree(w_d); cudaFree(x_d); cudaFree(lg_d); cudaFree(out_d); cudaFree(wgt_d);
    cudaFree(pick_d); cudaFree(eid_d); cudaFree(er_d); cudaFree(ofs_d);
    free(wf); free(x); free(lg); free(out); free(all); free(wgt); free(wq);
}

/* Logits for route_parts: fill 0 uniform in [-2, 2), 1 on a grid of
 * halves (exact ties, before and after a bias on a grid of quarters), 2
 * that grid with some values one ulp up (logits that differ but can round
 * to one probability). */
static float route_logit(int fill) {
    if (fill == 0) return 2.0f * frand();
    float v = (float)(int)(4.0f * frand()) * 0.5f;
    return fill == 2 && frand() > 0.0f ? nextafterf(v, 1e9f) : v;
}

/* Qwen4's indexer on the device (cu_qsa_store, cu_qsa_pick) against the
 * CPU's (qwen4_qsa_store, qwen4_qsa_pick): 2 slots of 300 positions, keys
 * of 128, 4 query heads, blocks of 4, a budget of 64 cells (sparse from
 * position 67). The positions run in steps of 1 to 7 rows of both slots;
 * after each, every row's picks against the CPU's (the device's dot sums
 * in another order, so a near tie may swap two blocks: at most 1% of the
 * rows), and the pooled keys within float rounding of the CPU's. */
static void qsa_parts(void) {
    enum { S = 2, P = 300, D = 128, H = 4, RT = 4, TOPK = 64, NB = P / RT + 1, MR = 16 };
    const int stride = TOPK + RT - 1;
    MoEConfig mc;
    Config cfg;
    memset(&mc, 0, sizeof(mc));
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers = 4;
    mc.has_linear_attn = 1; mc.full_attention_interval = 4; mc.attn_rope_dim = 64;
    mc.qsa_heads = H; mc.qsa_dim = D; mc.qsa_top_k = TOPK; mc.qsa_ratio = RT;
    static float freq[32], kn[D], scratch[2 * NB + 8];
    rope_precompute_freqs(freq, 64, 1e7f);
    for (int i = 0; i < D; i++) kn[i] = 1.0f + 0.01f * (float)(i % 7);
    Qwen4Indexer ix;
    memset(&ix, 0, sizeof(ix));
    ix.k_norm = kn;
    RunState st[S];
    for (int s = 0; s < S; s++) {
        memset(&st[s], 0, sizeof(st[s]));
        st[s].max_seq_len = P;
        st[s].q35_rope_freq = freq;
        st[s].q4_qsa = (float *)calloc(qwen4_qsa_floats(&cfg, &mc, P), sizeof(float));
    }
    float *kr = (float *)malloc((size_t)MR * D * 4), *q = (float *)malloc((size_t)MR * H * D * 4);
    float *kr_d = (float *)dev_copy(NULL, (size_t)MR * D * 4);
    float *q_d = (float *)dev_copy(NULL, (size_t)MR * H * D * 4);
    float *raw_d = (float *)dev_copy(NULL, (size_t)S * P * D * 4);
    float *pool_d = (float *)dev_copy(NULL, (size_t)S * NB * D * 4);
    float *kn_d = (float *)dev_copy(kn, sizeof(kn)), *fr_d = (float *)dev_copy(freq, sizeof(freq));
    float *sc_d = (float *)dev_copy(NULL, (size_t)MR * NB * 4);
    int *pos_d = (int *)dev_copy(NULL, MR * 4), *slot_d = (int *)dev_copy(NULL, MR * 4);
    int *sel_d = (int *)dev_copy(NULL, (size_t)MR * stride * 4);
    int *ns_d = (int *)dev_copy(NULL, MR * 4);
    int *sel = (int *)malloc((size_t)MR * stride * 4), ns[MR], ref[256];
    int ok = kr && q && sel && kr_d && q_d && raw_d && pool_d && kn_d && fr_d && sc_d && pos_d &&
             slot_d && sel_d && ns_d;
    uint32_t rs = 0x2468aceu;
    int rows_all = 0, same = 0, sparse = 0;
    for (int p0 = 0, step = 0; ok && p0 < P; step++) {
        const int c = 1 + step % 7 < P - p0 ? 1 + step % 7 : P - p0;
        int pos[MR], slot[MR], n = 0;
        for (int s = 0; s < S; s++)
            for (int i = 0; i < c; i++, n++) { pos[n] = p0 + i; slot[n] = s; }
        for (int i = 0; i < n * D; i++) {
            rs = rs * 1664525u + 1013904223u;
            kr[i] = (float)(rs >> 8) / (float)(1u << 23) - 1.0f;
        }
        for (int i = 0; i < n * H * D; i++) {
            rs = rs * 1664525u + 1013904223u;
            q[i] = ((float)(rs >> 8) / (float)(1u << 23) - 1.0f) * 0.2f;
        }
        for (int r = 0; r < n; r++)
            qwen4_qsa_store(&st[slot[r]], &mc, &ix, 3, kr + (size_t)r * D, pos[r], 1e-6f);
        ok = cudaMemcpy(kr_d, kr, (size_t)n * D * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(q_d, q, (size_t)n * H * D * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(pos_d, pos, (size_t)n * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(slot_d, slot, (size_t)n * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cu_qsa_store(NULL, kr_d, raw_d, pool_d, kn_d, fr_d, pos_d, slot_d, n, D, RT, P, 64,
                          1e-6f) == 0 &&
             cu_qsa_pick(NULL, q_d, pool_d, pos_d, slot_d, sc_d, sel_d, ns_d, n, H, D, RT,
                         TOPK / RT, P, stride) == 0 &&
             cudaMemcpy(ns, ns_d, (size_t)n * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(sel, sel_d, (size_t)n * stride * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int r = 0; ok && r < n; r++) {
            const int nc = qwen4_qsa_pick(&st[slot[r]], &mc, 3, q + (size_t)r * H * D, pos[r],
                                          scratch, ref);
            rows_all++;
            sparse += nc > 0;
            same += nc == ns[r] && memcmp(ref, sel + (size_t)r * stride, (size_t)nc * 4) == 0;
        }
        p0 += c;
    }
    /* The pooled keys against the CPU's (qwen4_qsa.c: they follow the raw keys). */
    double worst = 0;
    float *pool = (float *)malloc((size_t)S * NB * D * 4);
    ok = ok && pool &&
         cudaMemcpy(pool, pool_d, (size_t)S * NB * D * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int s = 0; ok && s < S; s++)
        for (int b = 0; b < P / RT; b++) {
            const float *cp = st[s].q4_qsa + (size_t)P * D + (size_t)b * D;
            const float *gp = pool + ((size_t)s * NB + b) * D;
            for (int i = 0; i < D; i++) {
                const double e = abs_err(gp[i], cp[i]);
                if (e > worst) worst = e;
            }
        }
    printf("  indexer, 2 slots x 300 positions in steps of 1-7 rows: %d/%d rows pick the CPU's "
           "cells (%d sparse); pooled keys within %.1e\n", same, rows_all, sparse, worst);
    TEST_ASSERT(ok, "indexer steps on the device");
    TEST_ASSERT(sparse > 0 && same >= rows_all - rows_all / 100,
                "the device's indexer picks the CPU's cells (but near ties)");
    TEST_ASSERT(worst < 1e-5, "the device's pooled keys are the CPU's");
    for (int s = 0; s < S; s++) free(st[s].q4_qsa);
    free(kr); free(q); free(sel); free(pool);
    cudaFree(kr_d); cudaFree(q_d); cudaFree(raw_d); cudaFree(pool_d); cudaFree(kn_d);
    cudaFree(fr_d); cudaFree(sc_d); cudaFree(pos_d); cudaFree(slot_d); cudaFree(sel_d);
    cudaFree(ns_d);
}

/* Part 7b: cu_moe_route has cu_moe_route_ref's picks and weights, bit for
 * bit, over expert counts, k, the three gatings, with and without a bias,
 * renormalised or scaled, with and without per-expert weight scales (Gemma
 * 4), on logits with and without ties. */
static void route_parts(void) {
    enum { RR = 37, RNE = 512, RK = 8, NNE = 7 };
    static const int nes[NNE] = {8, 32, 60, 64, 128, 256, 512}, ks[] = {1, 2, 4, 6, 8};
    float *lg = (float *)malloc((size_t)RR * RNE * 4), bias[RNE], esc[RNE];
    float *lg_d = (float *)dev_copy(NULL, (size_t)RR * RNE * 4);
    float *b_d = (float *)dev_copy(NULL, RNE * 4), *e_d = (float *)dev_copy(NULL, RNE * 4);
    float *w_d = (float *)dev_copy(NULL, RR * RK * 4), *wr_d = (float *)dev_copy(NULL, RR * RK * 4);
    int *p_d = (int *)dev_copy(NULL, RR * RK * 4), *pr_d = (int *)dev_copy(NULL, RR * RK * 4);
    int ok = lg && lg_d && b_d && e_d && w_d && wr_d && p_d && pr_d, cases = 0, bad = 0;
    TEST_ASSERT(ok, "router buffers on the device");
    for (int i = 0; i < RNE; i++) esc[i] = 0.5f + frand();
    ok = ok && cudaMemcpy(e_d, esc, RNE * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int fill = 0; ok && fill < 3; fill++) {
        for (int i = 0; i < RR * RNE; i++) lg[i] = route_logit(fill);
        for (int i = 0; i < RNE; i++)
            bias[i] = fill ? (float)(int)(2.0f * frand()) * 0.25f : frand();
        ok = cudaMemcpy(lg_d, lg, (size_t)RR * RNE * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(b_d, bias, RNE * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        for (int c = 0; ok && c < NNE * 5 * 3 * 2 * 2 * 2; c++) {
            const int ne = nes[c % NNE], k = ks[c / NNE % 5], gating = c / (NNE * 5) % 3;
            const int with_bias = c / (NNE * 15) % 2, norm = c / (NNE * 30) % 2;
            const float *b = with_bias ? b_d : NULL, scale = norm ? 0.0f : 2.5f;
            const float *e = c / (NNE * 60) % 2 ? e_d : NULL;
            int p[RR * RK], pr[RR * RK];
            float w[RR * RK], wr[RR * RK];
            ok = cu_moe_route(NULL, lg_d, b, e, p_d, w_d, RR, ne, k, gating, norm, scale, NULL, 0,
                              0) == 0 &&
                 cu_moe_route_ref(NULL, lg_d, b, e, pr_d, wr_d, RR, ne, k, gating, norm,
                                  scale) == 0 &&
                 cudaMemcpy(p, p_d, (size_t)RR * k * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(pr, pr_d, (size_t)RR * k * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(w, w_d, (size_t)RR * k * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(wr, wr_d, (size_t)RR * k * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            cases++;
            bad += ok && (memcmp(p, pr, (size_t)RR * k * 4) != 0 ||
                          memcmp(w, wr, (size_t)RR * k * 4) != 0);
        }
    }
    printf("  router: %d cases of %d rows (ne 8..512, k 1..8, gating 0/1/2, bias, escale, "
           "ties): %d differ from the thread-per-row kernel\n", cases, RR, bad);
    TEST_ASSERT(ok, "router steps ran");
    TEST_ASSERT(ok && bad == 0,
                "cu_moe_route has cu_moe_route_ref's picks and weights, bit for bit");
    cudaFree(lg_d); cudaFree(b_d); cudaFree(e_d); cudaFree(w_d); cudaFree(wr_d); cudaFree(p_d);
    cudaFree(pr_d);
    free(lg);
}

/* Part 7c (row 5-10, 2026-12-21): cu_moe_route's DeepSeek-V3 routing, sigmoid gating with a
 * selection-only bias and group-limited routing (8 groups, the best 4 kept), renormalised and
 * scaled, against moe_router.c's moe_router_select: the picks exactly and the weights within
 * 1e-6 relative, on 37 rows of 256 experts top 8 and of 64 experts top 4, groups on and off,
 * uniform logits and a grid of halves (ties). Dropping the bias or the groups moves picks
 * (counted), so each piece is seen. */
static void route_v3_parts(void) {
    enum { RR = 37, RNE = 256, RK = 8 };
    float *lg = (float *)malloc((size_t)RR * RNE * 4), sel[RNE];
    float *lg_d = (float *)dev_copy(NULL, (size_t)RR * RNE * 4);
    float *s_d = (float *)dev_copy(NULL, RNE * 4), *w_d = (float *)dev_copy(NULL, RR * RK * 4);
    int *p_d = (int *)dev_copy(NULL, RR * RK * 4);
    int ok = lg && lg_d && s_d && w_d && p_d, bad = 0, nobias = 0, nogroup = 0, cases = 0;
    TEST_ASSERT(ok, "router (DeepSeek-V3) buffers on the device");
    for (int c = 0; ok && c < 8; c++) {
        const int ne = c % 2 ? 64 : RNE, k = c % 2 ? 4 : RK, grp = c / 2 % 2 ? 8 : 0;
        for (int i = 0; i < RR * ne; i++) lg[i] = route_logit(c / 4);
        for (int i = 0; i < ne; i++) sel[i] = 0.5f * frand();
        int p[RR * RK];
        float w[RR * RK];
        ok = cudaMemcpy(lg_d, lg, (size_t)RR * ne * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(s_d, sel, (size_t)ne * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cu_moe_route(NULL, lg_d, NULL, NULL, p_d, w_d, RR, ne, k, 1, 1, 2.5f, s_d, grp,
                          4) == 0 &&
             cudaMemcpy(p, p_d, (size_t)RR * k * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(w, w_d, (size_t)RR * k * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int r = 0; ok && r < RR; r++) {
            float sc[RNE], cw[RK], s2[RNE], w2[RK];
            int cp[RK], p2[RK];
            const MoERouterOpts o = { MOE_GATING_SIGMOID, 1, 2.5f, sel, NULL, grp, 4 };
            memcpy(sc, lg + (size_t)r * ne, (size_t)ne * 4);
            moe_router_select(sc, cp, cw, ne, k, &o);
            for (int i = 0; i < k; i++)
                bad += cp[i] != p[r * k + i] ||
                       abs_err(w[r * k + i], cw[i]) > 1e-6f * fabsf(cw[i]);
            const MoERouterOpts o2 = { MOE_GATING_SIGMOID, 1, 2.5f, NULL, NULL, grp, 4 };
            memcpy(s2, lg + (size_t)r * ne, (size_t)ne * 4);
            moe_router_select(s2, p2, w2, ne, k, &o2);
            nobias += memcmp(p2, cp, (size_t)k * sizeof(int)) != 0;
            if (grp) {
                const MoERouterOpts o3 = { MOE_GATING_SIGMOID, 1, 2.5f, sel, NULL, 0, 0 };
                memcpy(s2, lg + (size_t)r * ne, (size_t)ne * 4);
                moe_router_select(s2, p2, w2, ne, k, &o3);
                nogroup += memcmp(p2, cp, (size_t)k * sizeof(int)) != 0;
            }
        }
        cases++;
    }
    printf("  router DeepSeek-V3: %d cases of %d rows (sigmoid, selection bias, 8 groups keep 4): "
           "%d picks or weights differ from moe_router_select; rows the bias moves %d, the "
           "groups %d\n", cases, RR, bad, nobias, nogroup);
    TEST_ASSERT(ok, "router (DeepSeek-V3) steps ran");
    TEST_ASSERT(ok && bad == 0, "cu_moe_route's selection bias and groups pick as moe_router.c");
    TEST_ASSERT(nobias > 0 && nogroup > 0, "the selection bias and the groups move some picks");
    cudaFree(lg_d); cudaFree(s_d); cudaFree(w_d); cudaFree(p_d);
    free(lg);
}

/* warp_sum's butterfly over 32 values, as the kernels run it: lane l adds
 * lane l ^ o's value for o = 16 .. 1 (every lane ends with lane 0's). */
static float warp_sum_model(const float *v0) {
    float v[32], u[32];
    memcpy(v, v0, sizeof(v));
    for (int o = 16; o > 0; o >>= 1) {
        for (int l = 0; l < 32; l++) u[l] = v[l] + v[l ^ o];
        memcpy(v, u, sizeof(v));
    }
    return v[0];
}

/* cu_rmsnorm's row as its 256 threads take it: thread t sums the squares of
 * elements t, t + 256, ... in index order (multiply-adds fused, as nvcc
 * contracts them), then block_sum's two warp_sum rounds. */
static void rmsnorm_model(const float *x, const float *w, float *out, int n, float eps) {
    float t[256], ws[32] = { 0 };
    for (int i = 0; i < 256; i++) {
        float s = 0.0f;
        for (int j = i; j < n; j += 256) s = fmaf(x[j], x[j], s);
        t[i] = s;
    }
    for (int k = 0; k < 8; k++) ws[k] = warp_sum_model(t + 32 * k);
    const float sc = 1.0f / sqrtf(warp_sum_model(ws) / (float)n + eps);
    for (int j = 0; j < n; j++) out[j] = x[j] * sc * w[j];
}

/* Part 8: the F16 outputs of cu_rmsnorm_h and cu_act_mul_h. */
static void f16_out_parts(void) {
    enum { R = 5, N = 1000, R32 = 2 };
    const size_t E = (size_t)R * N;
    float *x = (float *)malloc(E * 4), *w = (float *)malloc(N * 4), *u = (float *)malloc(E * 4);
    float *a = (float *)malloc(E * 4), *b = (float *)malloc(E * 4);
    uint16_t *ha = (uint16_t *)malloc(E * 2), *hb = (uint16_t *)malloc(E * 2);
    unsigned z = 12345;
    for (size_t i = 0; i < E; i++) {
        z = z * 1103515245u + 12345u;
        x[i] = ((float)(z >> 8) / 16777216.0f - 0.5f) * 8.0f;
        u[i] = ((float)(z & 0xffff) / 65536.0f - 0.5f) * 4.0f;
    }
    for (int i = 0; i < N; i++) w[i] = 0.5f + (float)(i % 7) * 0.25f;
    x[3] = 3e5f;   /* a row whose norm stays in range, and a product past F16's */
    u[N + 1] = 1e5f;
    x[N + 1] = 4.0f;
    /* Row 4 zero but for thread 0's four elements, 1000 and three 0.17s:
     * one at a time, each 0.17 squared falls below half an ulp of the
     * running 1e6 and drops out; summed in pairs first, two of them do not,
     * and the row's scale moves. */
    for (int i = 0; i < N; i++) x[4 * N + i] = 0.0f;
    x[4 * N] = 1000.0f;
    x[4 * N + 256] = x[4 * N + 512] = x[4 * N + 768] = 0.17f;
    float *x_d = (float *)dev_copy(x, E * 4), *w_d = (float *)dev_copy(w, N * 4);
    float *u_d = (float *)dev_copy(u, E * 4), *o_d = (float *)dev_copy(NULL, E * 4);
    float *g_d = (float *)dev_copy(NULL, E * 4);
    void *h_d = dev_copy(NULL, E * 2), *h2_d = dev_copy(NULL, E * 2);
    TEST_ASSERT(x && w && u && a && b && ha && hb && x_d && w_d && u_d && o_d && g_d && h_d && h2_d,
                "part 8 buffers");
    if (x_d && w_d && u_d && o_d && g_d && h_d && h2_d) {
        /* The norm: F32 as cu_rmsnorm's in rows [0, R32), the rest untouched;
         * F16 as cu_f32_to_f16 of cu_rmsnorm's in every row. */
        TEST_ASSERT(cu_rmsnorm(NULL, x_d, w_d, o_d, N, R, 1e-5f) == 0 &&
                    cu_f32_to_f16(NULL, o_d, h2_d, E) == 0 &&
                    cudaMemcpy(a, o_d, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(hb, h2_d, E * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemset(o_d, 0x7f, E * 4) == cudaSuccess &&
                    cu_rmsnorm_h(NULL, x_d, w_d, o_d, h_d, N, R, R32, 1e-5f) == 0 &&
                    cudaMemcpy(b, o_d, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(ha, h_d, E * 2, cudaMemcpyDeviceToHost) == cudaSuccess,
                    "run the norms");
        int untouched = 1;
        /* cu_rmsnorm sums a thread's elements in index order however many
         * loads it has in flight (row 5-244): its rows have the bits of a
         * one-at-a-time loop's. */
        int model = 1;
        for (int r = 0; r < R; r++) {
            float m[N];
            rmsnorm_model(x + (size_t)r * N, w, m, N, 1e-5f);
            model &= memcmp(m, a + (size_t)r * N, sizeof(m)) == 0;
        }
        TEST_ASSERT(model, "cu_rmsnorm: each row has the one-at-a-time loop's bits");
        /* cu_hc_norm (Qwen4's stream norm) the same, its rows as 5 streams
         * of one row, each with w as its gamma. */
        float *gm = (float *)malloc((size_t)R * N * 4), *hn = (float *)malloc(E * 4);
        float *gm_d = NULL, *hn_d = (float *)dev_copy(NULL, E * 4);
        int hc_ok = gm && hn && hn_d;
        for (int r = 0; hc_ok && r < R; r++) memcpy(gm + (size_t)r * N, w, N * 4);
        hc_ok = hc_ok && (gm_d = (float *)dev_copy(gm, (size_t)R * N * 4)) != NULL &&
                cu_hc_norm(NULL, x_d, gm_d, hn_d, 1, R, N, 1e-5f) == 0 &&
                cudaMemcpy(hn, hn_d, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int r = 0; hc_ok && r < R; r++) {
            float m[N];
            rmsnorm_model(x + (size_t)r * N, w, m, N, 1e-5f);
            hc_ok &= memcmp(m, hn + (size_t)r * N, sizeof(m)) == 0;
        }
        TEST_ASSERT(hc_ok, "cu_hc_norm: each stream has the one-at-a-time loop's bits");
        cudaFree(gm_d); cudaFree(hn_d);
        free(gm); free(hn);
        for (size_t i = (size_t)R32 * N; i < E; i++) {
            uint32_t v;
            memcpy(&v, &b[i], 4);
            untouched &= v == 0x7f7f7f7fu;
        }
        TEST_ASSERT(memcmp(a, b, (size_t)R32 * N * 4) == 0,
                    "cu_rmsnorm_h: F32 rows of cu_rmsnorm's bits");
        TEST_ASSERT(untouched, "cu_rmsnorm_h: no F32 write past rows32");
        TEST_ASSERT(memcmp(ha, hb, E * 2) == 0, "cu_rmsnorm_h: F16 rows of cu_f32_to_f16's bits");
        /* act_mul: the same, over the elements, a product past 65504 saturated. */
        TEST_ASSERT(cudaMemcpy(g_d, x, E * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cu_act_mul(NULL, g_d, u_d, E, 0) == 0 &&
                    cu_f32_to_f16(NULL, g_d, h2_d, E) == 0 &&
                    cudaMemcpy(a, g_d, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(hb, h2_d, E * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(g_d, x, E * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cu_act_mul_h(NULL, g_d, u_d, h_d, E, (size_t)R32 * N, 0) == 0 &&
                    cudaMemcpy(b, g_d, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(ha, h_d, E * 2, cudaMemcpyDeviceToHost) == cudaSuccess,
                    "run act_mul");
        TEST_ASSERT(memcmp(a, b, (size_t)R32 * N * 4) == 0,
                    "cu_act_mul_h: F32 of cu_act_mul's bits");
        const size_t e32 = (size_t)R32 * N;
        TEST_ASSERT(memcmp(b + e32, x + e32, (E - e32) * 4) == 0,
                    "cu_act_mul_h: g past n32 untouched");
        TEST_ASSERT(memcmp(ha, hb, E * 2) == 0, "cu_act_mul_h: F16 of cu_f32_to_f16's bits");
        TEST_ASSERT(a[N + 1] > 65504.0f && ha[N + 1] == 0x7bff, "cu_act_mul_h saturates to 65504");
        printf("  F16 outputs of the norm and act_mul: the bits of cu_f32_to_f16 (%d x %d)\n", R,
               N);
    }
    cudaFree(x_d); cudaFree(w_d); cudaFree(u_d); cudaFree(o_d); cudaFree(g_d); cudaFree(h_d);
    cudaFree(h2_d);
    free(x); free(w); free(u); free(a); free(b); free(ha); free(hb);
}

/* cu_argmax (row 5-193) against sample_argmax, the host's greedy pick, on
 * rows planted with its tie cases: two equal maxima (the lower index
 * wins), the maximum in the last slot, a NaN in front (a NaN at 0 is the
 * answer), NaNs elsewhere (never chosen), every value -inf, +0 beside -0
 * (equal: the lower index), and random rows; three row widths, one a
 * vocabulary not a multiple of the block. */
static void argmax_parts(void) {
    enum { R = 10 };
    static const int widths[3] = { 7, 1000, 49153 };
    for (int wi = 0; wi < 3; wi++) {
        const int n = widths[wi];
        const size_t pitch = (size_t)n + 3;
        float *h = (float *)malloc(R * pitch * sizeof(float));
        int ids[R], ref[R];
        unsigned s = 12345u + (unsigned)n;
        for (size_t i = 0; i < R * pitch; i++) {
            s = s * 1664525u + 1013904223u;
            h[i] = (float)(s >> 8) / (float)(1u << 24) - 0.5f;
        }
        float *r = h;
        r[n / 3] = r[(2 * n) / 3] = 9.0f;   /* row 0: two maxima */
        r = h + pitch;
        r[n - 1] = 9.0f;                    /* row 1: the last */
        r = h + 2 * pitch;
        r[0] = NAN; r[n / 2] = 9.0f;        /* row 2: NaN at 0 wins */
        r = h + 3 * pitch;
        for (int i = 1; i < n; i += 2) r[i] = NAN;
        r[n / 4 * 2] = 9.0f;                /* row 3: NaNs never chosen */
        r = h + 4 * pitch;
        for (int i = 0; i < n; i++) r[i] = -INFINITY;   /* row 4: 0 */
        r = h + 5 * pitch;
        for (int i = 0; i < n; i++) r[i] = -1.0f;
        r[n - 1] = 0.0f; r[n / 2] = -0.0f;  /* row 5: -0 before +0, equal */
        r = h + 6 * pitch;
        for (int i = 0; i < n; i++) r[i] = 3.0f;        /* row 6: all equal */
        float *d = (float *)dev_copy(h, R * pitch * sizeof(float));
        int *id_d = (int *)dev_copy(NULL, sizeof(ids));
        int ok = d && id_d && cu_argmax(NULL, d, id_d, R, n, pitch) == 0 &&
                 cudaMemcpy(ids, id_d, sizeof(ids), cudaMemcpyDeviceToHost) == cudaSuccess;
        int same = 0;
        for (int k = 0; ok && k < R; k++) {
            ref[k] = sample_argmax(h + k * pitch, n);
            same += ids[k] == ref[k];
        }
        printf("  cu_argmax, %d logits a row: %d/%d rows the host's pick (row 0 %d, row 2 %d)\n", n,
               same, R, ok ? ids[0] : -1, ok ? ids[2] : -1);
        TEST_ASSERT(ok && same == R, "cu_argmax picks sample_argmax's index, ties included");
        /* The EOS masks (cu_mask_ids then cu_argmax, as record_out runs
         * them): each row masks its own unmasked pick (the answer must move)
         * and its index 0 (a NaN there no longer wins), the host writing
         * -inf at the same entries before sample_argmax. Row 6 (all equal)
         * then picks index 1, row 0 its second maximum. */
        int list[1 + 2 * R], moved = 0;
        list[0] = 2 * R;
        for (int k = 0; ok && k < R; k++) {
            list[1 + 2 * k] = k * (int)pitch + ref[k];
            list[2 + 2 * k] = k * (int)pitch;
        }
        for (int k = 1; ok && k <= 2 * R; k++) h[list[k]] = -INFINITY;
        int *list_d = (int *)dev_copy(list, sizeof(list));
        ok = ok && list_d && cu_mask_ids(NULL, d, list_d, 4096) == 0 &&
             cu_argmax(NULL, d, id_d, R, n, pitch) == 0 &&
             cudaMemcpy(ids, id_d, sizeof(ids), cudaMemcpyDeviceToHost) == cudaSuccess;
        same = 0;
        for (int k = 0; ok && k < R; k++) {
            const int want = sample_argmax(h + k * pitch, n);
            same += ids[k] == want;
            moved += want != ref[k];
        }
        printf("  masked: %d/%d rows the host's masked pick, %d moved (row 0 %d, row 6 %d)\n", same,
               R, moved, ok ? ids[0] : -1, ok ? ids[6] : -1);
        TEST_ASSERT(ok && same == R && moved >= R - 1,
                    "cu_mask_ids + cu_argmax pick the host's argmax of the masked row");
        cudaFree(list_d);
        cudaFree(d);
        cudaFree(id_d);
        free(h);
    }
}
/* Part 9 (row 5-13, 2026-12-10): GPT-OSS's MoE pieces, as test_vk_ops' test_gpt_oss_moe and
 * its MXFP4 expert case. cu_moe_route's gating 2 (top 4 of 32 by raw logit plus a per-expert
 * logit bias, then a softmax of the 4 picks: moe_router.c's SOFTMAX_WEIGHT order), cu_moe_bias on
 * sorted and scattered rows, and cu_act_mul's act 3 (moe_experts.c's swiglu_oai, inputs past its
 * clamps at 7), each against a C reference: the picks exactly, the values within 1e-6
 * relative. Then MXFP4 experts (random codes, exponents 120..129 as the 20B's) through
 * cu_moe_gemv and, where the device runs it, cu_moe_gemm: plain_host's planes against the
 * CPU's tn_dequant_mxfp4 in double. */
enum { GR_R = 5, GR_NE = 32, GR_K = 4, GR_D = 24, GR_E = GR_R * GR_K, GR_N = 64 };

static void gpt_oss_route(const float *lg, const float *bias, int *pick, float *wgt) {
    for (int r = 0; r < GR_R; r++) {
        float sc[GR_NE], sel[GR_K], sum = 0.0f;
        int used[GR_NE] = { 0 };
        for (int e = 0; e < GR_NE; e++) sc[e] = lg[r * GR_NE + e] + bias[e];
        for (int i = 0; i < GR_K; i++) {
            int best = -1;
            for (int e = 0; e < GR_NE; e++)
                if (!used[e] && (best < 0 || sc[e] > sc[best])) best = e;
            used[best] = 1;
            pick[r * GR_K + i] = best;
            sel[i] = sc[best];
        }
        const float mx = sel[0];
        for (int i = 0; i < GR_K; i++) { sel[i] = expf(sel[i] - mx); sum += sel[i]; }
        for (int i = 0; i < GR_K; i++) wgt[r * GR_K + i] = sel[i] / sum;
    }
}

static void gpt_oss_pieces(void) {
    float lg[GR_R * GR_NE], bias[GR_NE], wgt[GR_E], wr[GR_E], eb[GR_NE * GR_D], y[GR_E * GR_D];
    float yb[2][GR_E * GR_D], g[GR_N], u[GR_N], gg[GR_N];
    int pick[GR_E], pr[GR_E], eid[GR_E], er[GR_E];
    for (int i = 0; i < GR_R * GR_NE; i++) lg[i] = 3.0f * frand();
    for (int e = 0; e < GR_NE; e++) bias[e] = frand();
    for (int i = 0; i < GR_NE * GR_D; i++) eb[i] = frand();
    for (int i = 0; i < GR_E * GR_D; i++) y[i] = frand();
    for (int i = 0; i < GR_E; i++) { eid[i] = (i * 7) % GR_NE; er[i] = (i * 3 + 2) % GR_E; }
    for (int i = 0; i < GR_N; i++) { g[i] = 12.0f * frand(); u[i] = 12.0f * frand(); }
    float *lg_d = (float *)dev_copy(lg, sizeof(lg)), *b_d = (float *)dev_copy(bias, sizeof(bias));
    float *w_d = (float *)dev_copy(NULL, sizeof(wgt)), *eb_d = (float *)dev_copy(eb, sizeof(eb));
    int *p_d = (int *)dev_copy(NULL, sizeof(pick)), *eid_d = (int *)dev_copy(eid, sizeof(eid));
    int *er_d = (int *)dev_copy(er, sizeof(er));
    float *y_d[2] = { (float *)dev_copy(y, sizeof(y)), (float *)dev_copy(y, sizeof(y)) };
    float *g_d = (float *)dev_copy(g, sizeof(g)), *u_d = (float *)dev_copy(u, sizeof(u));
    int ok = lg_d && b_d && w_d && eb_d && p_d && eid_d && er_d && y_d[0] && y_d[1] && g_d && u_d;
    ok = ok && cu_moe_route(NULL, lg_d, b_d, NULL, p_d, w_d, GR_R, GR_NE, GR_K, 2, 0, 0.0f, NULL, 0,
                            0) == 0 &&
         cu_moe_bias(NULL, y_d[0], eb_d, eid_d, er_d, GR_E, GR_D, 0) == 0 &&
         cu_moe_bias(NULL, y_d[1], eb_d, eid_d, er_d, GR_E, GR_D, 1) == 0 &&
         cu_act_mul(NULL, g_d, u_d, GR_N, 3) == 0 &&
         cudaMemcpy(pick, p_d, sizeof(pick), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(wgt, w_d, sizeof(wgt), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(yb[0], y_d[0], sizeof(y), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(yb[1], y_d[1], sizeof(y), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(gg, g_d, sizeof(gg), cudaMemcpyDeviceToHost) == cudaSuccess;
    TEST_ASSERT(ok, "GPT-OSS pieces on the device");
    double worst[3] = { 0, 0, 0 };
    gpt_oss_route(lg, bias, pr, wr);
    const int picks_same = ok && memcmp(pick, pr, sizeof(pick)) == 0;
    for (int i = 0; ok && i < GR_E; i++) worst[0] = fmax(worst[0], abs_err(wgt[i], wr[i]));
    for (int s = 0; ok && s < 2; s++)
        for (int i = 0; i < GR_E; i++) {
            const int o = s ? er[i] : i;
            for (int j = 0; j < GR_D; j++) {
                const float want = y[o * GR_D + j] + eb[eid[i] * GR_D + j];
                worst[1] = fmax(worst[1],
                                abs_err(yb[s][o * GR_D + j], want) / fmax(1.0, fabs(want)));
            }
        }
    for (int i = 0; ok && i < GR_N; i++) {
        const float x = g[i] < 7.0f ? g[i] : 7.0f;
        const float v = u[i] < -7.0f ? -7.0f : u[i] > 7.0f ? 7.0f : u[i];
        const float want = x / (1.0f + expf(-1.702f * x)) * (v + 1.0f);
        worst[2] = fmax(worst[2], abs_err(gg[i], want) / fmax(1.0, fabs(want)));
    }
    printf("  GPT-OSS MoE pieces: picks %s, weights %.1e, expert bias %.1e, swiglu_oai %.1e\n",
           picks_same ? "same" : "differ", worst[0], worst[1], worst[2]);
    TEST_ASSERT(picks_same, "cu_moe_route's softmax-of-the-picks gating picks as moe_router.c");
    TEST_ASSERT(ok && worst[0] < 1e-6,
                "cu_moe_route's softmax-of-the-picks weights match the CPU's");
    TEST_ASSERT(ok && worst[1] < 1e-6,
                "cu_moe_bias adds each entry's expert bias (sorted, scattered)");
    TEST_ASSERT(ok && worst[2] < 1e-6, "cu_act_mul's act 3 is moe_experts.c's swiglu_oai");
    cudaFree(lg_d); cudaFree(b_d); cudaFree(w_d); cudaFree(eb_d); cudaFree(p_d); cudaFree(eid_d);
    cudaFree(er_d); cudaFree(y_d[0]); cudaFree(y_d[1]); cudaFree(g_d); cudaFree(u_d);
}

/* One random GGUF block of expert type wt (MXFP4: exponents 120..129, as the 20B's; Q5_0 and
 * Q5_1: scales 0.004..0.006, Q5_1's mins -0.04..0.04) into blk, bb bytes. */
static void expert_block(int wt, unsigned char *blk, size_t bb) {
    for (size_t i = 0; i < bb; i++) blk[i] = (unsigned char)(int)((frand() + 1.0f) * 127.5f);
    if (wt == CU_WT_MXFP4) {
        blk[0] = (unsigned char)(120 + blk[0] % 10);
        return;
    }
    const uint16_t sc = dv_float_to_half(0.005f + 0.001f * frand());
    const uint16_t mn = dv_float_to_half(0.04f * frand());
    memcpy(blk, &sc, 2);
    if (wt == CU_WT_Q5_1) memcpy(blk + 2, &mn, 2);
}

/* Routed experts of a type read in its own blocks: ME experts of MD x MN (Q5_0, Q5_1: MD x
 * 224, inner width not a multiple of 256, as 26B-A4B's 704-wide down), MR rows of top MK,
 * through cu_moe_gemv (and cu_moe_gemm on tensor cores, F16 activations) against the CPU's
 * dequantizer (tn_dequant_mxfp4, gguf_dequant_q5_0 / _q5_1) in double, the weights laid out
 * as plain_host lays them: MXFP4's codes then exponents; Q5_x's nibbles, fifth bits, then
 * scales (Q5_1: scale and min). */
static void typed_experts(int wt, const char *name) {
    const int n = wt == CU_WT_MXFP4 ? MN : 224;
    const size_t e = (size_t)MD * n, nb = e / 32;
    const size_t bb = wt == CU_WT_MXFP4 ? 17 : wt == CU_WT_Q5_0 ? 22 : 24;
    const size_t sb = wt == CU_WT_Q5_1 ? 4 : 2;   /* Q5_x: the scale (and min) bytes */
    const size_t one = wt == CU_WT_MXFP4 ? e / 2 + nb : e / 2 + nb * (4 + sb);
    unsigned char *gg = (unsigned char *)malloc(nb * bb), *dv = (unsigned char *)malloc(one * ME);
    float *wf = (float *)malloc((size_t)ME * e * 4), *x = (float *)malloc((size_t)MR * n * 4);
    float *lg = (float *)malloc((size_t)MR * ME * 4);
    float *out = (float *)malloc((size_t)MR * MK * MD * 4);
    uint16_t *xh = (uint16_t *)malloc((size_t)MR * n * 2);
    int pick[MR * MK], ok = gg && dv && wf && x && lg && out && xh;
    for (int ex = 0; ok && ex < ME; ex++) {
        for (size_t b = 0; b < nb; b++) expert_block(wt, gg + b * bb, bb);
        float *we = wf + (size_t)ex * e;
        if (wt == CU_WT_MXFP4) tn_dequant_mxfp4(we, gg, e);
        else if (wt == CU_WT_Q5_0) gguf_dequant_q5_0(we, gg, e);
        else gguf_dequant_q5_1(we, gg, e);
        unsigned char *o = dv + (size_t)ex * one;
        for (size_t b = 0; b < nb; b++) {
            const unsigned char *blk = gg + b * bb;
            if (wt == CU_WT_MXFP4) {
                memcpy(o + b * 16, blk + 1, 16);
                o[nb * 16 + b] = blk[0];
            } else {
                memcpy(o + b * 16, blk + bb - 16, 16);
                memcpy(o + nb * 16 + b * 4, blk + sb, 4);
                memcpy(o + nb * 20 + b * sb, blk, sb);
            }
        }
    }
    for (int i = 0; ok && i < MR * n; i++) {
        x[i] = frand();
        xh[i] = dv_float_to_half(x[i]);
        x[i] = half_bits_to_float(xh[i]);   /* the GEMM's F16 inputs: both kernels read the same */
    }
    for (int i = 0; ok && i < MR * ME; i++) lg[i] = 2.0f * frand();
    void *w_d = ok ? dev_copy(dv, one * ME) : NULL;
    void *xh_d = ok ? dev_copy(xh, (size_t)MR * n * 2) : NULL;
    float *x_d = ok ? (float *)dev_copy(x, (size_t)MR * n * 4) : NULL;
    float *lg_d = ok ? (float *)dev_copy(lg, (size_t)MR * ME * 4) : NULL;
    float *out_d = (float *)dev_copy(NULL, (size_t)MR * MK * MD * 4);
    float *wgt_d = (float *)dev_copy(NULL, MR * MK * 4);
    int *pick_d = (int *)dev_copy(NULL, MR * MK * 4), *eid_d = (int *)dev_copy(NULL, MR * MK * 4);
    int *er_d = (int *)dev_copy(NULL, MR * MK * 4), *ofs_d = (int *)dev_copy(NULL, (ME + 1) * 4);
    ok = ok && w_d && xh_d && x_d && lg_d && out_d && wgt_d && pick_d && eid_d && er_d && ofs_d;
    const int E = MR * MK, gemm = cu_kq_gemm_usable();
    double worst[2] = { 0, 0 };
    for (int pass = 0; ok && pass < 1 + gemm; pass++) {
        ok = cu_moe_route(NULL, lg_d, NULL, NULL, pick_d, wgt_d, MR, ME, MK, 0, 1, 0.0f, NULL, 0,
                          0) == 0 &&
             cu_moe_sort(NULL, pick_d, eid_d, er_d, ofs_d, E, ME) == 0 &&
             (pass ? cu_moe_gemm(NULL, w_d, one, wt, xh_d, out_d, ofs_d, er_d, n, MD, ME, MK,
                                 MR, 1, 1)
                   : cu_moe_gemv(NULL, w_d, one, wt, x_d, out_d, ofs_d, er_d, n, MD, ME, MK, E,
                                 1, 1)) == 0 &&
             cudaMemcpy(out, out_d, (size_t)E * MD * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(pick, pick_d, sizeof(pick), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int i = 0; ok && i < E; i++) {
            double ref[MD];
            const float *we = wf + (size_t)pick[i] * e, *xr = x + (size_t)(i / MK) * n;
            for (int j = 0; j < MD; j++) {
                double s = 0;
                for (int c = 0; c < n; c++) s += (double)we[(size_t)j * n + c] * xr[c];
                ref[j] = s;
            }
            worst[pass] = fmax(worst[pass], rel_l2(out + (size_t)i * MD, ref, MD));
        }
    }
    printf("  %s experts vs the double reference: GEMV %.2e, tensor-core GEMM %s%.2e\n", name,
           worst[0], gemm ? "" : "(not run) ", worst[1]);
    char what[120];
    snprintf(what, sizeof(what), "%s expert steps", name);
    TEST_ASSERT(ok, what);
    snprintf(what, sizeof(what), "cu_moe_gemv's %s experts match the CPU's dequantized weights",
             name);
    TEST_ASSERT(ok && worst[0] < 1e-5, what);
    /* The tensor cores sum F16 products in F32: MXFP4's weights are exact in F16 (E2M1 x
     * 2^-9..2^0); Q5_x's are rounded to F16 there, about 5e-4 of each. */
    snprintf(what, sizeof(what), "cu_moe_gemm's %s experts match the CPU's dequantized weights",
             name);
    TEST_ASSERT(ok && worst[1] < (wt == CU_WT_MXFP4 ? 1e-5 : 2e-3), what);
    cudaFree(w_d); cudaFree(xh_d); cudaFree(x_d); cudaFree(lg_d); cudaFree(out_d); cudaFree(wgt_d);
    cudaFree(pick_d); cudaFree(eid_d); cudaFree(er_d); cudaFree(ofs_d);
    free(gg); free(dv); free(wf); free(x); free(lg); free(out); free(xh);
}

static void gpt_oss_parts(void) {
    gpt_oss_pieces();
    typed_experts(CU_WT_MXFP4, "MXFP4");
    typed_experts(CU_WT_Q5_0, "Q5_0");   /* row 5-239: Qwen1.5-MoE's down experts */
    typed_experts(CU_WT_Q5_1, "Q5_1");   /* Gemma 4 26B-A4B's */
}
#endif

int main(void) {
#if !defined(DAVROS_HAS_CUDA)
    printf("  (built without CUDA: make CUDA=1) skipped\n");
    TEST_SUMMARY();
#else
    int n = 0, dev = getenv("DAVROS_CU_DEVICE") ? atoi(getenv("DAVROS_CU_DEVICE")) : 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= dev) {
        printf("  (no " CU_API " device: %s) skipped\n", e != cudaSuccess ? cudaGetErrorString(e) : "none");
        TEST_SUMMARY();
    }
    const char *why = cudaSetDevice(dev) == cudaSuccess ? cu_kernels_check() : "cudaSetDevice failed";
    if (why) { printf("  (this build cannot run on the device: %s) skipped\n", why); TEST_SUMMARY(); }
    int major = 0, optin = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    unsigned mask = cu_attn_rows_setup(optin);
    printf("  device %d: compute %d.x, %d KiB shared memory per block, prompt attention mask %u\n", dev, major,
           optin / 1024, mask);
    if (!CU_TENSOR_CORES)   /* HIP: major is the gfx generation, and the mma kernels are PTX */
        TEST_ASSERT(mask == 0 && !cu_gemv_q8_mma_usable(), "HIP runs neither mma.sync kernel");
    else if (major >= 8)
        TEST_ASSERT(mask == (CU_ATTN_ROWS_HD64 | CU_ATTN_ROWS_HD128), "prompt attention runs both head widths");
    /* The tensor-core GEMV needs code built for compute 8.0 or newer, not
     * only a new device: PTX for an older architecture JIT-compiles to a
     * kernel without the mma instructions. */
    int mma = cu_gemv_q8_mma_usable();
    printf("  int8 tensor-core GEMV: %s\n", mma ? "available" : "unavailable");
    if (CU_TENSOR_CORES)
        TEST_ASSERT(major >= 8 || !mma, "a device below compute 8.0 never runs the int8 tensor-core GEMV");
    tn_simd_init();   /* the host router, part 7c's reference, runs the dispatched kernels */
    quant_widths();
    gemv_parts();
    kq8_form_lookup();
    fgemv_parts();
    kq_parts();
    moe_parts();
    moe_gemm_from_parts();
    route_parts();
    route_v3_parts();
    qsa_parts();
    f16_out_parts();
    gpt_oss_parts();
    attn_parts(mask);
    rope_parts();
    q35_scan_parts();
    allreduce_parts();
    argmax_parts();
    TEST_SUMMARY();
#endif
}
