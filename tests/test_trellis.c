/*
 * tests/test_trellis.c: the trellis codes (quant/trellis.h, quant/rht.h,
 * math/matmul_trellis.h), 2026-11-22.
 *
 * tests/trellis_ref.h holds results from LookAtMyQuant's own Python
 * (tools/trellis_ref.py: opgraph.codes.hadamard, viterbi, and
 * compiler_artifact.pack_trellis) on inputs this file regenerates.
 *
 *  1. The four tables hash to the sha256 of LookAtMyQuant's float32 values.
 *  2. The RHT (scalar and SIMD) equals hadamard(n) @ (s * x) for widths of
 *     every factor kind (p = 1, 2, 12, 20, 60).
 *  3. The Viterbi search (scalar and SIMD) finds LookAtMyQuant's paths:
 *     the same states and the same float32 cost, k = 1..4.
 *  4. tr_pack_row packs them as pack_trellis does; tr_state reads them back.
 *  5. The GEMV (one token: scalar, SIMD; several tokens) equals the
 *     product with the decoded matrix, the paths agree bit for bit, and a
 *     token's result does not depend on the batch.
 *  6. tr_encode + the DV_TR tensor round trip: the reconstruction error of
 *     a Gaussian matrix falls with k.
 */
#include "test_harness.h"
#include "core/sha256.h"
#include "math/matmul_trellis.h"
#include "memory/aligned_alloc.h"
#include "quant/rht.h"
#include "quant/trellis.h"
#include "threading/thread_pool.h"
#include "trellis_ref.h"

#include <stdint.h>
#include <string.h>

static uint32_t xs_next(uint32_t *s) {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

/* trellis_ref.py's gauss(): Irwin-Hall, float64, then float32. */
static void gauss(float *out, int count, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < count; i++) {
        double v = 0.0;
        for (int j = 0; j < 12; j++) v += xs_next(&s) / 4294967296.0;
        out[i] = (float)(v - 6.0);
    }
}

static uint64_t fnv_u32(const uint32_t *v, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++)
        for (int b = 0; b < 4; b++) { h ^= (v[i] >> (8 * b)) & 0xffu; h *= 1099511628211ull; }
    return h;
}

static uint64_t fnv_states(const uint16_t *st, int n) {
    uint32_t tmp[TR_REF_COLS];
    for (int j = 0; j < n; j++) tmp[j] = st[j];
    return fnv_u32(tmp, (size_t)n);
}

static void test_tables(void) {
    static const char *want[4] = {
        "67f0c3586c1dfab633c3c65624bc0b88ee0fdff07a768b83eb05294ef8f1ecdc",
        "3641c0f971142e456126bd9b7c87ee2c172aead57e725cd635bebc04f8f4b54f",
        "d0499e89a43f054ac467f004cbbaf1372d4c0e4a3c0120f738e8d1e4a950878a",
        "1a157013d96850f2d5e0c522b708c652afb454eccf32308588b3f47dd06d5846",
    };
    for (int k = 1; k <= 4; k++) {
        Sha256 s;
        unsigned char d[32];
        char hex[65];
        sha256_init(&s);
        sha256_update(&s, tr_table(k), sizeof(float) * TR_STATES);
        sha256_final(&s, d);
        sha256_to_hex(d, hex);
        TEST_ASSERT(strcmp(hex, want[k - 1]) == 0, "table sha256 matches LookAtMyQuant's");
    }
    TEST_ASSERT(tr_table(0) == NULL && tr_table(5) == NULL, "no table for k outside 1..4");
}

static void test_rht(void) {
    for (int c = 0; c < TR_REF_RHT_N; c++) {
        const TrRefRht *ref = &tr_ref_rht[c];
        const int n = ref->n;
        TrRhtPlan pl;
        TEST_ASSERT(tr_rht_plan_init(&pl, n) == 0, "width has a Hadamard construction");
        float *x = malloc(sizeof(float) * (size_t)n), *y = malloc(sizeof(float) * (size_t)n);
        float tmp[128];
        uint32_t signs[96];
        gauss(x, n, 1000u + (uint32_t)n);
        memcpy(y, x, sizeof(float) * (size_t)n);
        tr_signs_from_seed(signs, n, 77u + (uint64_t)n);
        tr_rht_scalar(&pl, x, signs, tmp);
        tr_rht(&pl, y, signs, tmp);
        double worst = 0.0;
        int same = 1;
        for (int i = 0; i < TR_REF_RHT_SAMPLES; i++) {
            const double e = fabs((double)x[ref->idx[i]] - ref->y[i]);
            if (e > worst) worst = e;
            if (fabsf(x[ref->idx[i]] - y[ref->idx[i]]) > 1e-5f) same = 0;
        }
        if (worst >= 2e-5) printf("  n=%d worst |rht - hadamard| %.3g\n", n, worst);
        TEST_ASSERT(worst < 2e-5, "RHT equals LookAtMyQuant's hadamard(n) @ (s * x)");
        TEST_ASSERT(same, "SIMD RHT equals the scalar one");
        free(x);
        free(y);
        tr_rht_plan_free(&pl);
    }
    int a, p;
    TEST_ASSERT(tr_rht_factor(2560, &a, &p) == 0 && a == 128 && p == 20, "2560 = 128 * 20");
    TEST_ASSERT(tr_rht_factor(960, &a, &p) == 0 && a == 16 && p == 60, "960 = 16 * 60");
    TEST_ASSERT(tr_rht_factor(8960, &a, &p) == 0 && a == 64 && p == 140, "8960 = 64 * 140");
    TEST_ASSERT(tr_rht_factor(7, &a, &p) != 0, "7 has no construction");
}

static void test_viterbi(void) {
    const int n = TR_REF_COLS;
    float *x = malloc(sizeof(float) * TR_REF_ROWS * n);
    uint16_t st[TR_REF_COLS], st2[TR_REF_COLS];
    uint32_t packed[TR_REF_ROWS * (TR_REF_COLS + 31) / 32 * 4];
    for (int c = 0; c < 4; c++) {
        const TrRefViterbi *ref = &tr_ref_viterbi[c];
        const int k = ref->k;
        void *scr = tn_aligned_alloc(tr_viterbi_scratch_bytes(n, k), 64);
        gauss(x, TR_REF_ROWS * n, 500u + (uint32_t)k);
        int cost_ok = 1, states_ok = 1, simd_ok = 1, path_ok = 1, read_ok = 1;
        const size_t rw = tr_row_words(n, k);
        for (int r = 0; r < TR_REF_ROWS; r++) {
            const float c1 = tr_viterbi_row_scalar(x + r * n, n, k, tr_table(k), st, scr);
            const float c2 = tr_viterbi_row(x + r * n, n, k, tr_table(k), st2, scr);
            if (c1 != ref->cost[r]) cost_ok = 0;
            if (fnv_states(st, n) != ref->states_fnv[r]) states_ok = 0;
            if (c2 != c1 || memcmp(st, st2, sizeof(st)) != 0) simd_ok = 0;
            if (tr_pack_row(packed + r * rw, st, n, k) != 0) path_ok = 0;
            for (int j = 0; j < n; j++)
                if (tr_state(packed + r * rw, tr_padded(n), k, j) != st[j]) read_ok = 0;
        }
        TEST_ASSERT(cost_ok, "Viterbi cost equals opgraph.codes.viterbi's (float32)");
        TEST_ASSERT(states_ok, "Viterbi states equal opgraph.codes.viterbi's");
        TEST_ASSERT(simd_ok, "SIMD Viterbi equals the scalar one");
        TEST_ASSERT(path_ok, "the states are a trellis path from 0");
        TEST_ASSERT(read_ok, "tr_state reads every packed state back");
        TEST_ASSERT(fnv_u32(packed, rw * TR_REF_ROWS) == ref->packed_fnv,
                    "tr_pack_row equals compiler_artifact.pack_trellis");
        tn_aligned_free(scr);
    }
    uint16_t bad[3] = { 1, 4, 3 };   /* 4 >> 2 = 1 = 1 & 1023, then 3 >> 2 = 0 != 4 & 1023 */
    TEST_ASSERT(tr_is_path(bad, 2, 2) && !tr_is_path(bad, 3, 2), "tr_is_path checks each step");
    TEST_ASSERT(!tr_is_path((const uint16_t[]){ 4 }, 1, 2), "a path starts below 2^k");
    free(x);
}

/* Encodes a Gaussian d x n matrix at k bits and checks the GEMV paths. */
static void check_gemv(int n, int d, int k, ThreadPool *tp, double *rel_err) {
    float *w = malloc(sizeof(float) * (size_t)n * d), *x = malloc(sizeof(float) * (size_t)n * 3);
    gauss(w, n * d, 9u + (uint32_t)(n + k));
    gauss(x, n * 3, 31u + (uint32_t)n);
    TrEncoded e;
    TEST_ASSERT(tr_encode(&e, w, n, d, k, 1234, tp) == TN_OK, "tr_encode");
    /* Through the tensor bytes, as a file would carry it. */
    const size_t bytes = tr_tensor_bytes(k, (uint64_t)n, (uint64_t)d);
    void *blob = tn_aligned_alloc(bytes, 64);
    TrMatrix m;
    TEST_ASSERT(tr_tensor_write(&e.m, blob, bytes) == 0, "tr_tensor_write");
    TEST_ASSERT(tr_matrix_from_tensor(&m, "t", k, n, d, blob, bytes - 4) != TN_OK,
                "a short tensor is refused");
    TEST_ASSERT(tr_matrix_from_tensor(&m, "t", k, n, d, blob, bytes) == TN_OK, "from tensor");
    /* The dense reference: W' = decode rows, y = W' (R x) in double. */
    TrRhtPlan pl;
    tr_rht_plan_init(&pl, n);
    float *xr = malloc(sizeof(float) * (size_t)n * 3), *row = malloc(sizeof(float) * (size_t)n);
    float tmp[160];
    memcpy(xr, x, sizeof(float) * (size_t)n * 3);
    for (int t = 0; t < 3; t++) tr_rht(&pl, xr + t * n, m.sign_bits, tmp);
    float *y1 = malloc(sizeof(float) * (size_t)d * 3), *ys = malloc(sizeof(float) * (size_t)d);
    float *yb = malloc(sizeof(float) * (size_t)d * 3);
    TEST_ASSERT(tr_matmul(y1, x, &m, 1, tp) == 0, "tr_matmul one token");
    TEST_ASSERT(tr_matmul_scalar(ys, x, &m, 1, tp) == 0, "tr_matmul_scalar");
    TEST_ASSERT(tr_matmul(yb, x, &m, 3, tp) == 0, "tr_matmul three tokens");
    double worst = 0.0, ref2 = 0.0;
    int same = 1, batch_same = 1;
    for (int r = 0; r < d; r++) {
        tr_decode_row(&m, 0, r, row);
        for (int t = 0; t < 3; t++) {
            double y = 0.0, scale = 0.0;
            for (int j = 0; j < n; j++) {
                y += (double)row[j] * xr[t * n + j];
                scale += fabs((double)row[j] * xr[t * n + j]);
            }
            const float got = t == 0 ? y1[r] : yb[t * d + r];
            const double e2 = fabs(got - y) / (scale + 1e-30);
            if (e2 > worst) worst = e2;
        }
        if (ys[r] != y1[r]) same = 0;
        if (yb[r] != y1[r]) batch_same = 0;
        /* The rotation is orthogonal: e.sq_err is also the error in W's basis. */
        for (int j = 0; j < n; j++) ref2 += (double)w[(size_t)r * n + j] * w[(size_t)r * n + j];
    }
    TEST_ASSERT(worst < 1e-5, "GEMV equals the decoded matrix times R x");
    TEST_ASSERT(same, "SIMD GEMV row equals the scalar row bit for bit");
    TEST_ASSERT(batch_same, "a token's result does not depend on the batch");
    *rel_err = e.sq_err / ref2;
    free(w); free(x); free(xr); free(row); free(y1); free(ys); free(yb);
    tn_aligned_free(blob);
    tr_rht_plan_free(&pl);
    tr_encoded_free(&e);
}

static void test_gemv_encode(void) {
    ThreadPool *tp = threadpool_create(4);
    double err[5] = { 0 };
    for (int k = 1; k <= 4; k++) check_gemv(320, 37, k, tp, &err[k]);
    printf("  relative squared error k=1..4: %.4f %.4f %.4f %.4f\n", err[1], err[2], err[3],
           err[4]);
    TEST_ASSERT(err[1] > err[2] && err[2] > err[3] && err[3] > err[4], "error falls with k");
    /* LookAtMyQuant's Gaussian MSE at these widths: about 0.33/0.11/0.035/0.010. */
    TEST_ASSERT(err[2] < 0.14 && err[3] < 0.05 && err[4] < 0.015, "error near QTIP's");
    double e;
    check_gemv(960, 9, 3, NULL, &e);    /* a Paley factor of 60, no pool */
    check_gemv(44, 5, 2, tp, &e);       /* p = 44: a tail of 4 columns past the chunks */
    TrEncoded bad;
    float w[100] = { 0 };
    TEST_ASSERT(tr_encode(&bad, w, 100, 1, 2, 1, NULL) == TN_ERR_INVALID_CONFIG,
                "a width with no Hadamard construction is refused");
    threadpool_destroy(tp);
}

int main(void) {
    RUN_TEST(test_tables);
    RUN_TEST(test_rht);
    RUN_TEST(test_viterbi);
    RUN_TEST(test_gemv_encode);
    TEST_SUMMARY();
}
