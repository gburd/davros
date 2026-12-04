/*
 * tests/test_mamba2.c — 2026-11-17, the Mamba-2 (SSD) mixer of Nemotron-H.
 *
 * A tiny synthetic layer (dim 16, 4 heads of 4, 2 groups, d_state 8, d_conv
 * 4) against a scalar re-derivation that keeps the whole input history and
 * recomputes the conv window from it (not the rolling state the code keeps):
 *  1. decode, one row per call, 7 positions: every output within 1e-5;
 *  2. a 7-row prompt chunk gives the same bits as 7 single-row calls, and
 *     leaves the same conv and SSM state;
 *  3. a chunk split 3 + 4 equals the 7-row chunk (state carried exactly);
 *  4. the output scale multiplies the output; the grouped norm is per group;
 *  5. bad shapes are refused.
 */
#include "test_harness.h"
#include "core/weights.h"
#include "math/simd_dispatch.h"
#include "sampling/rng.h"
#include "threading/thread_pool.h"
#include "transformer/mamba2.h"

#define DIM 16
#define DI 16      /* 4 heads x head_dim 4 */
#define NH 4
#define NG 2
#define DS 8
#define DC 4
#define CD (DI + 2 * NG * DS)       /* conv_dim 48 */
#define DP (2 * DI + 2 * NG * DS + NH) /* d_in_proj 68 */
#define T 7

typedef struct {
    float in[DP * DIM], cw[CD * DC], cb[CD], dtb[NH], A[NH], D[NH], norm[DI], out[DIM * DI];
} Tiny;

static void tiny_fill(Tiny *t, unsigned long long seed) {
    unsigned long long r;
    rng_seed(&r, seed);
    float *all = (float *)t;
    for (size_t i = 0; i < sizeof(*t) / sizeof(float); i++) all[i] = (rng_float(&r) - 0.5f) * 0.8f;
    for (int h = 0; h < NH; h++) t->A[h] = -(0.3f + 0.4f * (float)h);
    for (int i = 0; i < DI; i++) t->norm[i] = 0.5f + rng_float(&r);
}

static Mamba2Layer tiny_layer(const Tiny *t) {
    Mamba2Layer L = { (const uint8_t *)t->in, WEIGHT_TYPE_F32, 1.0f, t->cw, t->cb, t->dtb, t->A,
                      t->D, t->norm, (const uint8_t *)t->out, WEIGHT_TYPE_F32, 1.0f };
    return L;
}
static const Mamba2Shape SH = { DI, DS, NG, NH, DC, 1e-5f, 0.0f };

static double sp(double v) { return v > 20.0 ? v : log1p(exp(v)); }
static double silu(double v) { return v / (1.0 + exp(-v)); }

/* Reference over positions 0..n-1 of xs ([n][DIM]); outs [n][DIM]. */
static void reference(const Tiny *t, const float *xs, int n, double *outs) {
    static double proj[T][DP];
    double S[NH][DI / NH][DS] = { { { 0 } } };
    for (int p = 0; p < n; p++)
        for (int o = 0; o < DP; o++) {
            double a = 0;
            for (int i = 0; i < DIM; i++) a += (double)t->in[o * DIM + i] * xs[p * DIM + i];
            proj[p][o] = a;
        }
    for (int p = 0; p < n; p++) {
        double xbc[CD], y[DI];
        for (int c = 0; c < CD; c++) {
            double a = t->cb[c];
            for (int k = 0; k < DC; k++) {
                int q = p - (DC - 1) + k;   /* tap k reads position q (zero before 0) */
                if (q >= 0) a += (double)t->cw[c * DC + k] * proj[q][DI + c];
            }
            xbc[c] = silu(a);
        }
        for (int h = 0; h < NH; h++) {
            int g = h / (NH / NG);
            double dt = sp(proj[p][2 * DI + 2 * NG * DS + h] + t->dtb[h]);
            double dA = exp(dt * t->A[h]);
            for (int i = 0; i < DI / NH; i++) {
                double x = xbc[h * (DI / NH) + i], acc = 0;
                for (int k = 0; k < DS; k++) {
                    S[h][i][k] = S[h][i][k] * dA + xbc[DI + g * DS + k] * x * dt;
                    acc += S[h][i][k] * xbc[DI + NG * DS + g * DS + k];
                }
                y[h * (DI / NH) + i] = (acc + t->D[h] * x) * silu(proj[p][h * (DI / NH) + i]);
            }
        }
        for (int g = 0; g < NG; g++) {
            double ss = 0;
            for (int i = 0; i < DI / NG; i++) ss += y[g * (DI / NG) + i] * y[g * (DI / NG) + i];
            double inv = 1.0 / sqrt(ss / (DI / NG) + 1e-5);
            for (int i = 0; i < DI / NG; i++) y[g * (DI / NG) + i] *= inv * t->norm[g * (DI / NG) + i];
        }
        for (int o = 0; o < DIM; o++) {
            double a = 0;
            for (int i = 0; i < DI; i++) a += (double)t->out[o * DI + i] * y[i];
            outs[p * DIM + o] = a;
        }
    }
}

static float g_conv[CD * (DC - 1)], g_ssm[DI * DS];
static void state_zero(void) { memset(g_conv, 0, sizeof(g_conv)); memset(g_ssm, 0, sizeof(g_ssm)); }

static void test_decode_matches_reference(void) {
    static Tiny t;
    tiny_fill(&t, 77);
    Mamba2Layer L = tiny_layer(&t);
    float xs[T * DIM], out[DIM];
    unsigned long long r;
    rng_seed(&r, 5);
    for (int i = 0; i < T * DIM; i++) xs[i] = rng_float(&r) * 2.0f - 1.0f;
    double ref[T * DIM];
    reference(&t, xs, T, ref);
    state_zero();
    double worst = 0;
    for (int p = 0; p < T; p++) {
        TEST_ASSERT(mamba2_forward_rows(out, xs + p * DIM, 1, DIM, &L, &SH, g_conv, g_ssm, NULL) == TN_OK,
                    "decode row runs");
        for (int o = 0; o < DIM; o++) {
            double e = fabs(out[o] - ref[p * DIM + o]);
            if (e > worst) worst = e;
        }
    }
    printf("  worst |decode - reference| over %d positions: %.2e\n", T, worst);
    TEST_ASSERT(worst < 1e-5, "decode == scalar reference (conv history, grouped scan, norm)");
}

static void test_prompt_equals_decode(void) {
    static Tiny t;
    tiny_fill(&t, 91);
    Mamba2Layer L = tiny_layer(&t);
    float xs[T * DIM], one[T * DIM], all[T * DIM], split[T * DIM];
    unsigned long long r;
    rng_seed(&r, 6);
    for (int i = 0; i < T * DIM; i++) xs[i] = rng_float(&r) * 2.0f - 1.0f;
    ThreadPool *tp = threadpool_create(3);
    state_zero();
    for (int p = 0; p < T; p++) mamba2_forward_rows(one + p * DIM, xs + p * DIM, 1, DIM, &L, &SH, g_conv, g_ssm, tp);
    float c1[CD * (DC - 1)], s1[DI * DS];
    memcpy(c1, g_conv, sizeof(c1));
    memcpy(s1, g_ssm, sizeof(s1));
    state_zero();
    TEST_ASSERT(mamba2_forward_rows(all, xs, T, DIM, &L, &SH, g_conv, g_ssm, tp) == TN_OK, "chunk runs");
    TEST_ASSERT(memcmp(one, all, sizeof(all)) == 0, "a 7-row chunk == 7 decode rows, bit for bit");
    TEST_ASSERT(memcmp(c1, g_conv, sizeof(c1)) == 0 && memcmp(s1, g_ssm, sizeof(s1)) == 0,
                "the chunk leaves the decode rows' conv and SSM state");
    state_zero();
    mamba2_forward_rows(split, xs, 3, DIM, &L, &SH, g_conv, g_ssm, tp);
    mamba2_forward_rows(split + 3 * DIM, xs + 3 * DIM, 4, DIM, &L, &SH, g_conv, g_ssm, tp);
    TEST_ASSERT(memcmp(split, all, sizeof(all)) == 0, "3 + 4 rows == 7 rows (state carried)");
    threadpool_destroy(tp);
}

static void test_scale_and_shape(void) {
    static Tiny t;
    tiny_fill(&t, 13);
    Mamba2Layer L = tiny_layer(&t);
    float x[DIM], a[DIM], b[DIM];
    for (int i = 0; i < DIM; i++) x[i] = 0.1f * (float)(i - 8);
    state_zero();
    mamba2_forward_rows(a, x, 1, DIM, &L, &SH, g_conv, g_ssm, NULL);
    L.out_scale = 0.25f;
    state_zero();
    mamba2_forward_rows(b, x, 1, DIM, &L, &SH, g_conv, g_ssm, NULL);
    int ok = 1;
    for (int i = 0; i < DIM; i++) ok &= fabsf(b[i] - 0.25f * a[i]) <= 1e-6f * (1.0f + fabsf(a[i]));
    TEST_ASSERT(ok, "out_scale multiplies the output");
    Mamba2Shape bad = SH;
    bad.n_group = 3;
    TEST_ASSERT(mamba2_forward_rows(a, x, 1, DIM, &L, &bad, g_conv, g_ssm, NULL) == TN_ERR_INVALID_ARGS,
                "n_group not dividing n_head is refused");
    bad = SH;
    bad.d_conv = 1;
    TEST_ASSERT(!mamba2_shape_ok(&bad), "d_conv 1 is refused");
    L.in_type = WEIGHT_TYPE_Q4K;
    TEST_ASSERT(mamba2_forward_rows(a, x, 1, DIM, &L, &SH, g_conv, g_ssm, NULL) == TN_ERR_INVALID_ARGS,
                "an unsupported projection type is refused");
}

int main(void) {
    tn_simd_init();
    RUN_TEST(test_decode_matches_reference);
    RUN_TEST(test_prompt_equals_decode);
    RUN_TEST(test_scale_and_shape);
    TEST_SUMMARY();
}
