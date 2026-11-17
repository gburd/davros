/*
 * tests/test_latent_moe.c — 2026-11-17, Nemotron-H's latent MoE FFN.
 *
 * A synthetic layer (dim 256, latent 256, 6 IQ2_XXS experts of 256, top 2,
 * a 256-wide IQ2_XXS shared expert, Q8_0 latent projections, F32 router,
 * selection bias, sigmoid gating, norm, scale 5) against a reference that
 * dequantizes every weight and computes in double:
 *  1. each row within 1e-4 (relative L2) of a reference that rounds the
 *     activations as the kernels do (Q8_0 for the Q8_0 latent projections,
 *     Q8K for the IQ2_XXS experts), so routing, the latent projections, the
 *     weights and the shared expert are checked, not the rounding;
 *  2. the selection bias steers the choice but not the weights: an expert
 *     with a large bias is picked, at its unbiased probability;
 *  3. three rows at once give each row the bits it gets alone.
 */
#include "test_harness.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "math/matmul_q4k.h"
#include "math/q8_0_act.h"
#include "math/simd_dispatch.h"
#include "sampling/rng.h"
#include "threading/thread_pool.h"
#include "transformer/latent_moe.h"

#define DIM 256
#define LAT 256
#define NE 6
#define TOPK 2
#define HD 256
#define SHD 256
#define IQ_ROW (HD / 256 * 66)     /* every IQ2_XXS row here has 256 columns */
#define Q8_ROW(n) ((n) / 32 * 34)

static uint16_t f32_to_fp16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000, exp = (u >> 23) & 0xFF, mant = u & 0x7FFFFF;
    if (exp <= 112) return (uint16_t)sign;
    return (uint16_t)(sign | ((exp - 112) << 10) | (mant >> 13));
}

static void fill_iq2(uint8_t *p, size_t rows, unsigned long long *r) {
    for (size_t i = 0; i < rows * IQ_ROW; i++) p[i] = (uint8_t)(rng_float(r) * 256.0f);
    for (size_t b = 0; b < rows; b++) {
        uint16_t d = f32_to_fp16(0.0008f + 0.0008f * rng_float(r));
        memcpy(p + b * IQ_ROW, &d, 2);
    }
}
static void fill_q8(uint8_t *p, int rows, int n, unsigned long long *r) {
    for (int i = 0; i < rows * Q8_ROW(n); i++) p[i] = (uint8_t)(rng_float(r) * 256.0f);
    for (int b = 0; b < rows * n / 32; b++) {
        uint16_t d = f32_to_fp16(0.0004f + 0.0004f * rng_float(r));
        memcpy(p + (size_t)b * 34, &d, 2);
        for (int i = 2; i < 34; i++) if ((int8_t)p[b * 34 + i] == -128) p[b * 34 + i] = 0x81;
    }
}

typedef struct {
    uint8_t up[NE * HD * IQ_ROW], down[NE * LAT * IQ_ROW];
    uint8_t ush[SHD * IQ_ROW], dsh[DIM * IQ_ROW];
    uint8_t ldown[LAT * Q8_ROW(DIM)], lup[DIM * Q8_ROW(LAT)];
    float router[NE * DIM], bias[NE];
} Model;

static LatentMoELayer layer_of(const Model *m) {
    LatentMoELayer L;
    memset(&L, 0, sizeof(L));
    L.n_expert = NE; L.top_k = TOPK; L.hdim = HD; L.latent = LAT;
    L.router = m->router; L.sel_bias = m->bias;
    L.up_exps = m->up; L.down_exps = m->down;
    L.up_type = L.down_type = GGUF_TYPE_IQ2_XXS;
    L.latent_down = m->ldown; L.latent_down_type = WEIGHT_TYPE_Q8_0;
    L.latent_up = m->lup; L.latent_up_type = WEIGHT_TYPE_Q8_0;
    L.up_sh = m->ush; L.down_sh = m->dsh;
    L.sh_type = L.sh_down_type = GGUF_TYPE_IQ2_XXS; L.sh_hdim = SHD;
    L.ropts.gating_func = MOE_GATING_SIGMOID; L.ropts.norm_weights = 1; L.ropts.weights_scale = 5.0f;
    return L;
}

/* y[rows] = W x for a dequantized weight, in double. */
static void ref_mv(double *y, const uint8_t *w, int type, int rows, int n, const double *x) {
    static float row[4096];
    size_t rb = type == GGUF_TYPE_IQ2_XXS ? (size_t)n / 256 * 66 : (size_t)Q8_ROW(n);
    for (int i = 0; i < rows; i++) {
        gguf_dequant(row, w + (size_t)i * rb, type, (size_t)n);
        double a = 0;
        for (int j = 0; j < n; j++) a += (double)row[j] * x[j];
        y[i] = a;
    }
}
static void relu2(double *v, int n) { for (int i = 0; i < n; i++) v[i] = v[i] > 0 ? v[i] * v[i] : 0; }

/* v rounded as an activation for a weight of `type` (Q8_0 or Q8K blocks). */
static void act_round(double *v, int n, int type) {
    float f[4096];
    for (int i = 0; i < n; i++) f[i] = (float)v[i];
    if (type == GGUF_TYPE_Q8_0) {
        TnQ8_0ActBlock a[4096 / 32];
        tn_quantize_q8_0_act(a, f, n / 32);
        for (int i = 0; i < n; i++) v[i] = (double)a[i / 32].qs[i % 32] * a[i / 32].d;
    } else {
        TnQ8KActBlock a[4096 / 256];
        tn_quantize_q8k(a, f, n / 256);
        for (int i = 0; i < n; i++) v[i] = (double)a[i / 256].qs[i % 256] * a[i / 256].d;
    }
}

/* The reference FFN of one row; *picked gets the chosen experts. */
static void reference(const Model *m, const float *xf, double *out, int *picked, double *pw) {
    double x[DIM], x0[DIM], xk[DIM], p[NE], sel[NE], lat[LAT], moe[LAT], h[HD], o[LAT];
    for (int i = 0; i < DIM; i++) x[i] = x0[i] = xk[i] = xf[i];
    act_round(x0, DIM, GGUF_TYPE_Q8_0);
    act_round(xk, DIM, GGUF_TYPE_IQ2_XXS);
    for (int e = 0; e < NE; e++) {
        double a = 0;
        for (int i = 0; i < DIM; i++) a += (double)m->router[e * DIM + i] * x[i];
        p[e] = 1.0 / (1.0 + exp(-a));
        sel[e] = p[e] + m->bias[e];
    }
    double sum = 0;
    for (int k = 0; k < TOPK; k++) {
        int best = -1;
        for (int e = 0; e < NE; e++) {
            int used = 0;
            for (int j = 0; j < k; j++) used |= picked[j] == e;
            if (!used && (best < 0 || sel[e] > sel[best])) best = e;
        }
        picked[k] = best;
        sum += p[best];
    }
    ref_mv(lat, m->ldown, GGUF_TYPE_Q8_0, LAT, DIM, x0);
    act_round(lat, LAT, GGUF_TYPE_IQ2_XXS);
    memset(moe, 0, sizeof(moe));
    for (int k = 0; k < TOPK; k++) {
        const int e = picked[k];
        pw[k] = p[e] / sum * 5.0;
        ref_mv(h, m->up + (size_t)e * HD * IQ_ROW, GGUF_TYPE_IQ2_XXS, HD, LAT, lat);
        relu2(h, HD);
        act_round(h, HD, GGUF_TYPE_IQ2_XXS);
        ref_mv(o, m->down + (size_t)e * LAT * IQ_ROW, GGUF_TYPE_IQ2_XXS, LAT, HD, h);
        for (int i = 0; i < LAT; i++) moe[i] += pw[k] * o[i];
    }
    act_round(moe, LAT, GGUF_TYPE_Q8_0);
    ref_mv(out, m->lup, GGUF_TYPE_Q8_0, DIM, LAT, moe);
    double hs[SHD], os[DIM];
    ref_mv(hs, m->ush, GGUF_TYPE_IQ2_XXS, SHD, DIM, xk);
    relu2(hs, SHD);
    act_round(hs, SHD, GGUF_TYPE_IQ2_XXS);
    ref_mv(os, m->dsh, GGUF_TYPE_IQ2_XXS, DIM, SHD, hs);
    for (int i = 0; i < DIM; i++) out[i] += os[i];
}

static double rel_l2(const float *a, const double *b, int n) {
    double e = 0, s = 0;
    for (int i = 0; i < n; i++) { e += (a[i] - b[i]) * (a[i] - b[i]); s += b[i] * b[i]; }
    return sqrt(e / (s > 0 ? s : 1));
}

static Model g_m;

static void build(unsigned long long seed) {
    unsigned long long r;
    rng_seed(&r, seed);
    fill_iq2(g_m.up, NE * HD, &r);
    fill_iq2(g_m.down, NE * LAT, &r);
    fill_iq2(g_m.ush, SHD, &r);
    fill_iq2(g_m.dsh, DIM, &r);
    fill_q8(g_m.ldown, LAT, DIM, &r);
    fill_q8(g_m.lup, DIM, LAT, &r);
    for (int i = 0; i < NE * DIM; i++) g_m.router[i] = (rng_float(&r) - 0.5f) * 0.2f;
    for (int e = 0; e < NE; e++) g_m.bias[e] = (rng_float(&r) - 0.5f) * 0.1f;
}

static void test_matches_reference(void) {
    build(41);
    LatentMoELayer L = layer_of(&g_m);
    TEST_ASSERT(latent_moe_layer_ok(&L, DIM), "layer accepted");
    unsigned long long r;
    rng_seed(&r, 9);
    float x[3 * DIM], out[3 * DIM], one[DIM];
    for (int i = 0; i < 3 * DIM; i++) x[i] = rng_float(&r) * 2.0f - 1.0f;
    ThreadPool *tp = threadpool_create(3);
    TEST_ASSERT(latent_moe_forward_rows(out, x, 3, DIM, &L, tp) == TN_OK, "three rows run");
    double worst = 0;
    int same = 1;
    for (int k = 0; k < 3; k++) {
        double ref[DIM], pw[TOPK];
        int picked[TOPK];
        reference(&g_m, x + k * DIM, ref, picked, pw);
        double e = rel_l2(out + k * DIM, ref, DIM);
        if (e > worst) worst = e;
        TEST_ASSERT(latent_moe_forward_rows(one, x + k * DIM, 1, DIM, &L, tp) == TN_OK, "one row runs");
        same &= memcmp(one, out + k * DIM, sizeof(one)) == 0;
    }
    printf("  worst relative L2 error vs the double reference: %.2e\n", worst);
    TEST_ASSERT(worst < 1e-4, "latent MoE == reference (activations rounded alike)");
    TEST_ASSERT(same, "three rows at once == each row alone, bit for bit");
    threadpool_destroy(tp);
}

/* With a large bias on expert 4 it is always chosen, at its unbiased weight:
 * using the biased probability for the weight moves the output. */
static void test_bias_selects_only(void) {
    build(42);
    g_m.bias[4] = 10.0f;
    LatentMoELayer L = layer_of(&g_m);
    float x[DIM], out[DIM];
    unsigned long long r;
    rng_seed(&r, 11);
    for (int i = 0; i < DIM; i++) x[i] = rng_float(&r) * 2.0f - 1.0f;
    double ref[DIM], pw[TOPK];
    int picked[TOPK];
    reference(&g_m, x, ref, picked, pw);
    TEST_ASSERT(picked[0] == 4, "the biased expert is picked first");
    TEST_ASSERT(pw[0] < 4.0, "its weight is the unbiased probability (not ~5)");
    TEST_ASSERT(latent_moe_forward_rows(out, x, 1, DIM, &L, NULL) == TN_OK, "runs without a pool");
    double e = rel_l2(out, ref, DIM);
    printf("  biased-selection relative L2 error: %.2e\n", e);
    TEST_ASSERT(e < 1e-4, "bias picks the expert, weight stays unbiased");
    L.top_k = NE + 1;
    TEST_ASSERT(latent_moe_forward_rows(out, x, 1, DIM, &L, NULL) == TN_ERR_INVALID_ARGS,
                "top_k past the expert count is refused");
}

int main(void) {
    tn_simd_init();
    RUN_TEST(test_matches_reference);
    RUN_TEST(test_bias_selects_only);
    TEST_SUMMARY();
}
