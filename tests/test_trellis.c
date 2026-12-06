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
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "core/gguf_reader.h"
#include "core/sha256.h"
#include "math/matmul_trellis.h"
#include "memory/aligned_alloc.h"
#include "quant/lamq_artifact.h"
#include "quant/quant_mix.h"
#include "quant/trellis_hessian.h"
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
            const float c1 = tr_viterbi_row_scalar(x + r * n, n, k, tr_table(k), 0, st, scr);
            const float c2 = tr_viterbi_row(x + r * n, n, k, tr_table(k), 0, st2, scr);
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
    const size_t bytes = tr_tensor_bytes(&e.m);
    void *blob = tn_aligned_alloc(bytes, 64);
    TrMatrix m;
    size_t got_size = 0;
    tr_tensor_write(&e.m, blob);
    TEST_ASSERT(tr_tensor_parse(&m, "t", blob, bytes - 4, (uint64_t)n, (uint64_t)d, &got_size)
                != TN_OK, "a short tensor is refused");
    TEST_ASSERT(tr_tensor_parse(&m, "t", blob, bytes, (uint64_t)n, (uint64_t)d + 1, &got_size)
                != TN_OK, "a shape that differs from the header is refused");
    TEST_ASSERT(tr_tensor_parse(&m, "t", blob, bytes, (uint64_t)n, (uint64_t)d, &got_size)
                == TN_OK && got_size == bytes, "parse the written tensor");
    TEST_ASSERT(m.g[0].table == tr_table(k), "the built-in table is referenced, not stored");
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

/* Two groups of different k, interleaved rows (row maps) and an own table,
 * as LookAtMyQuant's files carry them: the GEMV and the tensor round trip
 * put each row's result in its matrix row. */
static void test_groups(void) {
    const int n = 64, d = 6;
    float w[6 * 64], x[64], table[TR_STATES];
    gauss(w, d * n, 4242u);
    gauss(x, n, 77u);
    for (int s = 0; s < TR_STATES; s++) table[s] = tr_table(3)[s] * 0.5f;
    TrEncoded a, b;
    float wa[3 * 64], wb[3 * 64];
    for (int i = 0; i < 3; i++) {   /* group a: rows 0, 2, 4; group b: 1, 3, 5 */
        memcpy(wa + i * n, w + (2 * i) * n, sizeof(float) * n);
        memcpy(wb + i * n, w + (2 * i + 1) * n, sizeof(float) * n);
    }
    TEST_ASSERT(tr_encode(&a, wa, n, 3, 2, 5, NULL) == TN_OK, "encode group a");
    TEST_ASSERT(tr_encode(&b, wb, n, 3, 3, 5, NULL) == TN_OK, "encode group b");
    const int32_t map_a[3] = { 0, 2, 4 }, map_b[3] = { 1, 3, 5 };
    TrMatrix m = { n, d, a.signs, 2, { { 2, 3, a.codes, a.scales, map_a, tr_table(2) },
                                       { 3, 3, b.codes, b.scales, map_b, table } } };
    float y[6], ya[3], yb[3];
    TEST_ASSERT(tr_matmul(y, x, &m, 1, NULL) == 0, "grouped GEMV");
    tr_matmul(ya, x, &a.m, 1, NULL);
    b.m.g[0].table = table;
    tr_matmul(yb, x, &b.m, 1, NULL);
    int ok = 1;
    for (int i = 0; i < 3; i++) ok &= y[2 * i] == ya[i] && y[2 * i + 1] == yb[i];
    TEST_ASSERT(ok, "each group's rows land in their matrix rows");
    const size_t bytes = tr_tensor_bytes(&m);
    uint32_t *blob = malloc(bytes);
    tr_tensor_write(&m, blob);
    TrMatrix p;
    size_t sz;
    TEST_ASSERT(tr_tensor_parse(&p, "g", blob, bytes, n, d, &sz) == TN_OK && sz == bytes,
                "grouped tensor parses");
    float y2[6];
    tr_matmul(y2, x, &p, 1, NULL);
    TEST_ASSERT(memcmp(y, y2, sizeof(y)) == 0 && p.g[1].table != tr_table(3),
                "the parsed tensor gives the same product, with its own table");
    /* A row covered twice is refused. */
    const size_t map_b_at = 6 + 2 + 8 + 3 + 3 * tr_row_words(n, 2) + 3;
    blob[map_b_at] = 0;
    TEST_ASSERT(tr_tensor_parse(&p, "g", blob, bytes, n, d, &sz) != TN_OK,
                "a row map covering a row twice is refused");
    free(blob);
    tr_encoded_free(&a);
    tr_encoded_free(&b);
}

/* A one-tensor GGUF in memory with a DV_TRELLIS tensor of `bytes` bytes
 * (cut short by `cut`): gguf_read_header sizes it from the record. */
static TernaryError read_one(const void *blob, size_t bytes, size_t cut, int n, int d,
                             GGUFHeader *hdr, unsigned char *file) {
    unsigned char *p = file;
    const uint32_t ver = 3, nd = 2, type = GGUF_TYPE_DV_TRELLIS;
    const uint64_t nt = 1, nkv = 0, nl = 1, dims[2] = { (uint64_t)n, (uint64_t)d }, off = 0;
    memcpy(p, "GGUF", 4); p += 4;
    memcpy(p, &ver, 4); p += 4;
    memcpy(p, &nt, 8); p += 8;
    memcpy(p, &nkv, 8); p += 8;
    memcpy(p, &nl, 8); p += 8;
    *p++ = 'w';
    memcpy(p, &nd, 4); p += 4;
    memcpy(p, dims, 16); p += 16;
    memcpy(p, &type, 4); p += 4;
    memcpy(p, &off, 8); p += 8;
    const size_t head = ((size_t)(p - file) + 31) / 32 * 32;
    memset(p, 0, head - (size_t)(p - file));
    memcpy(file + head, blob, bytes - cut);
    return gguf_read_header(hdr, file, head + bytes - cut);
}

static void test_gguf_type(void) {
    const int n = 96, d = 4;
    float w[4 * 96];
    gauss(w, n * d, 3u);
    TrEncoded e;
    TEST_ASSERT(tr_encode(&e, w, n, d, 4, 9, NULL) == TN_OK, "encode");
    const size_t bytes = tr_tensor_bytes(&e.m);
    void *blob = malloc(bytes);
    tr_tensor_write(&e.m, blob);
    unsigned char *file = tn_aligned_alloc(bytes + 256, 64);
    static GGUFHeader hdr;
    TEST_ASSERT(read_one(blob, bytes, 0, n, d, &hdr, file) == TN_OK &&
                hdr.tensors[0].size_bytes == bytes, "the reader sizes a DV_TRELLIS tensor");
    gguf_header_free(&hdr);
    TEST_ASSERT(read_one(blob, bytes, 8, n, d, &hdr, file) != TN_OK,
                "a truncated DV_TRELLIS record is refused by the reader");
    gguf_header_free(&hdr);
    TEST_ASSERT(read_one(blob, bytes, 0, n, d + 1, &hdr, file) != TN_OK,
                "a record whose shape differs from the tensor's is refused");
    gguf_header_free(&hdr);
    TEST_ASSERT(strcmp(gguf_type_name(GGUF_TYPE_DV_TRELLIS), "DV_TRELLIS") == 0, "type name");
    tn_aligned_free(file);
    free(blob);
    tr_encoded_free(&e);
}

/* tr(E H E^T) for E = W - decode(e), in the rotated basis where e lives:
 * E' = W R^T - Wq' and Hr = R H R^T (R applied to H's rows, then to the
 * rows of the transpose), so tr(E' Hr E'^T). */
static double weighted_err(const float *w, const TrEncoded *e, const float *h, int n, int d) {
    TrRhtPlan pl;
    tr_rht_plan_init(&pl, n);
    float *hr = malloc(sizeof(float) * (size_t)n * n), *q = malloc(sizeof(float) * (size_t)n);
    float *row = malloc(sizeof(float) * (size_t)n), tmp[64];
    memcpy(hr, h, sizeof(float) * (size_t)n * n);
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < n; i++) tr_rht(&pl, hr + (size_t)i * n, e->m.sign_bits, tmp);
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) {
                const float t = hr[(size_t)i * n + j];
                hr[(size_t)i * n + j] = hr[(size_t)j * n + i];
                hr[(size_t)j * n + i] = t;
            }
    }
    double tot = 0.0;
    for (int r = 0; r < d; r++) {
        memcpy(row, w + (size_t)r * n, sizeof(float) * (size_t)n);
        tr_rht(&pl, row, e->m.sign_bits, tmp);
        tr_decode_row(&e->m, 0, r, q);
        for (int j = 0; j < n; j++) row[j] -= q[j];
        for (int i = 0; i < n; i++) {
            double hi = 0.0;
            for (int j = 0; j < n; j++) hi += (double)hr[(size_t)i * n + j] * row[j];
            tot += row[i] * hi;
        }
    }
    free(hr); free(q); free(row);
    tr_rht_plan_free(&pl);
    return tot;
}

/* Block LDLQ against opgraph.codes.ldlq_words on the same W, H and signs:
 * the same states, so the same H-weighted error (to float32 rounding of
 * the error sum here), well below the unweighted encoder's. */
static void test_ldlq(void) {
    const int n = TR_REF_LDLQ_N, d = TR_REF_LDLQ_D, T = TR_REF_LDLQ_T;
    float *x = malloc(sizeof(float) * (size_t)T * n), *w = malloc(sizeof(float) * (size_t)d * n);
    float *h = calloc((size_t)n * n, sizeof(float));
    double *hd = calloc((size_t)n * n, sizeof(double));
    gauss(x, T * n, 11u);
    for (int t = 0; t < T; t++)
        for (int j = 0; j < n; j++) x[(size_t)t * n + j] = (float)((double)x[(size_t)t * n + j] * (1.0 + j % 7));
    for (int t = 0; t < T; t++)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) hd[(size_t)i * n + j] += (double)x[(size_t)t * n + i] * x[(size_t)t * n + j];
    for (size_t i = 0; i < (size_t)n * n; i++) h[i] = (float)hd[i];
    gauss(w, d * n, 12u);
    ThreadPool *tp = threadpool_create(3);
    TrLdlqEnv env;
    TEST_ASSERT(tr_ldlq_env_init(&env, h, n, 99, tp) == TN_OK, "LDLQ environment");
    for (int c = 0; c < 4; c++) {
        const TrRefLdlq *ref = &tr_ref_ldlq[c];
        TrEncoded e, e1, ep;
        TEST_ASSERT(tr_encode_ldlq(&e, w, d, ref->k, &env, tp) == TN_OK, "tr_encode_ldlq");
        TEST_ASSERT(tr_encode_ldlq(&e1, w, d, ref->k, &env, NULL) == TN_OK, "on the caller");
        tr_encode(&ep, w, n, d, ref->k, 99, NULL);
        const double we = weighted_err(w, &e, h, n, d), wp = weighted_err(w, &ep, h, n, d);
        int same = 0, total = 0, threads_same = 1;
        float *q = malloc(sizeof(float) * (size_t)n), *q1 = malloc(sizeof(float) * (size_t)n);
        for (int r = 0; r < d; r++) {
            tr_decode_row(&e.m, 0, r, q);
            tr_decode_row(&e1.m, 0, r, q1);
            if (memcmp(q, q1, sizeof(float) * (size_t)n)) threads_same = 0;
            const uint32_t *row = e.m.g[0].codes + (size_t)r * tr_row_words(n, ref->k);
            for (int j = 0; j < n; j++, total++) same += tr_state(row, tr_padded(n), ref->k, j) == ref->states[r][j];
        }
        printf("  k=%d weighted err %.6g (LookAtMyQuant %.6g, without H %.6g / %.6g), states %d/%d\n",
               ref->k, we, ref->werr, wp, ref->werr_rtn, same, total);
        TEST_ASSERT(same == total, "every state equals ldlq_words'");
        TEST_ASSERT(fabs(we - ref->werr) < 1e-4 * ref->werr, "weighted error equals ldlq_words'");
        TEST_ASSERT(fabs(wp - ref->werr_rtn) < 1e-4 * ref->werr_rtn,
                    "the plain encoder's weighted error equals ldlq_words(H=None)'s");
        TEST_ASSERT(threads_same, "the result does not depend on the pool");
        free(q); free(q1);
        tr_encoded_free(&e); tr_encoded_free(&e1); tr_encoded_free(&ep);
    }
    tr_ldlq_env_free(&env);
    threadpool_destroy(tp);
    free(x); free(w); free(h); free(hd);
}

/* tests/assets/lamq_tiny: an opgraph-packed-1 file LookAtMyQuant's own
 * compiler_artifact.write_artifact wrote (tools/trellis_ref.py): one matrix
 * of two row groups (k 2 and 3, interleaved rows, the second with its own
 * table).  davros reads it without re-encoding: the decoded rows equal
 * decode_rotated's bytes, W x equals LookAtMyQuant's product, and the
 * DV_TRELLIS round trip keeps it. */
static void test_lamq_artifact(void) {
    LamqArtifact a;
    TEST_ASSERT(lamq_open(&a, "tests/assets/lamq_tiny", 1) == TN_OK, "lamq_open");
    TEST_ASSERT(a.n_matrices == 1 && a.n_unsupported == 0, "one grouped trellis matrix");
    if (a.n_matrices != 1) { lamq_close(&a); return; }
    const TrMatrix *m = &a.mat[0].m;
    TEST_ASSERT(strcmp(a.mat[0].name, "model.layers.0.mlp.up_proj.weight") == 0, "its name");
    TEST_ASSERT(m->n == TR_REF_LAMQ_N && m->d == TR_REF_LAMQ_D && m->n_groups == 2, "its shape");
    float dec[TR_REF_LAMQ_D * TR_REF_LAMQ_N];
    for (int g = 0; g < m->n_groups; g++)
        for (int r = 0; r < m->g[g].rows; r++)
            tr_decode_row(m, g, r, dec + (size_t)m->g[g].row_map[r] * m->n);
    uint32_t bits[TR_REF_LAMQ_D * TR_REF_LAMQ_N];
    memcpy(bits, dec, sizeof(bits));
    TEST_ASSERT(fnv_u32(bits, TR_REF_LAMQ_D * TR_REF_LAMQ_N) == tr_ref_lamq_decoded_fnv,
                "decoded rows equal compiler_artifact.decode_rotated, bit for bit");
    float x[TR_REF_LAMQ_N], y[TR_REF_LAMQ_D];
    gauss(x, TR_REF_LAMQ_N, 32u);
    TEST_ASSERT(tr_matmul(y, x, m, 1, NULL) == 0, "GEMV on the file's matrix");
    double worst = 0.0;
    for (int r = 0; r < TR_REF_LAMQ_D; r++) {
        const double e = fabs(y[r] - tr_ref_lamq_y[r]) / (1.0 + fabs(tr_ref_lamq_y[r]));
        if (e > worst) worst = e;
    }
    TEST_ASSERT(worst < 1e-5, "W x equals LookAtMyQuant's (hadamard(n) diag(s) x, float64)");
    const size_t bytes = tr_tensor_bytes(m);
    void *blob = malloc(bytes);
    tr_tensor_write(m, blob);
    TrMatrix p;
    size_t sz;
    float y2[TR_REF_LAMQ_D];
    TEST_ASSERT(tr_tensor_parse(&p, "lamq", blob, bytes, TR_REF_LAMQ_N, TR_REF_LAMQ_D, &sz) == TN_OK,
                "as a DV_TRELLIS tensor");
    tr_matmul(y2, x, &p, 1, NULL);
    TEST_ASSERT(memcmp(y, y2, sizeof(y)) == 0, "the DV_TRELLIS copy gives the same product");
    free(blob);
    lamq_close(&a);
    LamqArtifact b;
    TEST_ASSERT(lamq_open(&b, "tests/assets", 1) != TN_OK, "a directory without a manifest is refused");
}

/* A copy of tests/assets/lamq_tiny with its manifest's text `from`
 * replaced by `to`, in a fresh directory under $TMPDIR: lamq_open must
 * refuse it (review F3: a bad group row count sized a buffer before it was
 * checked). */
static void lamq_mutant_refused(const char *from, const char *to, const char *what) {
    char dir[512], path[600];
    snprintf(dir, sizeof(dir), "%s", tn_test_tmp("davros_lamq_XXXXXX"));
    if (!mkdtemp(dir)) { TEST_ASSERT(0, "mkdtemp"); return; }
    FILE *f = fopen("tests/assets/lamq_tiny/artifact.json", "rb");
    char text[8192];
    size_t n = f ? fread(text, 1, sizeof(text) - 1, f) : 0;
    if (f) fclose(f);
    text[n] = '\0';
    char *at = strstr(text, from);
    TEST_ASSERT(at != NULL, what);
    if (!at) return;
    snprintf(path, sizeof(path), "%s/artifact.json", dir);
    f = fopen(path, "wb");
    fwrite(text, 1, (size_t)(at - text), f);
    fputs(to, f);
    fputs(at + strlen(from), f);
    fclose(f);
    snprintf(path, sizeof(path), "%s/weights.bin", dir);
    FILE *in = fopen("tests/assets/lamq_tiny/weights.bin", "rb"), *out = fopen(path, "wb");
    TEST_ASSERT(in && out, "copy the blob");
    if (in && out) {
        char buf[4096];
        size_t k;
        while ((k = fread(buf, 1, sizeof(buf), in)) > 0) fwrite(buf, 1, k, out);
    }
    if (in) fclose(in);
    if (out) fclose(out);
    /* verify 0: the checksums would catch some mutants before the bound
     * checks do, and a converter may skip them on a trusted file. */
    LamqArtifact a;
    TEST_ASSERT(lamq_open(&a, dir, 0) != TN_OK, what);
    unlink(path);
    snprintf(path, sizeof(path), "%s/artifact.json", dir);
    unlink(path);
    rmdir(dir);
}

static void test_lamq_refused(void) {
    /* Group 0 has "rows": 4 of the matrix's 8. */
    lamq_mutant_refused("\"rows\":4,\"start_state\"", "\"rows\":-1,\"start_state\"",
                        "a negative group row count is refused");
    /* Group 1 negative: the old reader sized the row-map buffer from the
     * sum (one row short), then wrote group 0's map past it. */
    lamq_mutant_refused("g1\",\"kind\":\"trellis\",\"padded_columns\":96,\"rows\":4",
                        "g1\",\"kind\":\"trellis\",\"padded_columns\":96,\"rows\":-1",
                        "a negative row count in a later group is refused (no overflow)");
    lamq_mutant_refused("\"rows\":4,\"start_state\"", "\"rows\":4000000,\"start_state\"",
                        "a group larger than the matrix is refused");
    lamq_mutant_refused("\"rows\":4,\"start_state\"", "\"rows\":3,\"start_state\"",
                        "groups that do not cover every row are refused");
    lamq_mutant_refused("\"shape\":[8,96]", "\"shape\":[8,99999999999]",
                        "a column count past int is refused");
}

/* --quantize --type TR<k>: which tensors get a trellis code. */
static void test_mix(void) {
    int ft = -1;
    TEST_ASSERT(qmix_ftype_parse("tr3", &ft, NULL) == 0 && ft == QMIX_FTYPE_TR3, "TR3 parses");
    TEST_ASSERT(qmix_type_parse("TR2") == QMIX_TYPE_TR(2) && qmix_type_parse("tr5") < 0,
                "--tensor-type takes TR1..TR4 only");
    TEST_ASSERT(qmix_trellis_k(QMIX_TYPE_TR(4)) == 4 && qmix_trellis_k(GGUF_TYPE_Q4_K) == 0, "k");
    QmixState qs;
    memset(&qs, 0, sizeof(qs));
    qs.ftype = QMIX_FTYPE_TR3;
    const char *names[3];
    names[0] = "token_embd.weight";
    names[1] = "blk.0.attn_q.weight";
    names[2] = "blk.0.ffn_down.weight";
    qmix_prepare(&qs, names, 3);
    TEST_ASSERT(qmix_tensor_type(&qs, "blk.0.attn_q.weight", 2, 576, GGUF_TYPE_F16) == QMIX_TYPE_TR(3),
                "a projection gets TR3");
    TEST_ASSERT(qmix_tensor_type(&qs, "blk.0.ffn_down.weight", 2, 1536, GGUF_TYPE_F16) ==
                QMIX_TYPE_TR(3), "ffn_down (1536 = 128 * 12) gets TR3");
    TEST_ASSERT(qmix_tensor_type(&qs, "token_embd.weight", 2, 576, GGUF_TYPE_F16) == GGUF_TYPE_Q8_0,
                "the tied embedding gets the Q8_0 floor");
    TEST_ASSERT(qs.n_fallback == 0, "the floor is not a fallback");
    TEST_ASSERT(qmix_tensor_type(&qs, "blk.0.attn_k.weight", 2, 100, GGUF_TYPE_F16) == GGUF_TYPE_F16 &&
                qs.n_fallback == 1, "a width with no Hadamard construction falls back");
    TEST_ASSERT(qmix_tensor_type(&qs, "blk.0.attn_norm.weight", 1, 576, GGUF_TYPE_F32) == GGUF_TYPE_F32,
                "norms stay");
    int l = -1;
    TEST_ASSERT(trh_input_of("blk.7.ffn_up.weight", &l) == 2 && l == 7, "ffn_up reads input 2");
    TEST_ASSERT(trh_input_of("blk.3.attn_output.weight", &l) == 1 && l == 3, "o reads input 1");
    TEST_ASSERT(trh_input_of("token_embd.weight", &l) < 0, "the embedding is no projection");
}

/* --tensor-type patterns match whole dot-separated parts of a name (row
 * 5-146): output=F16 sets the head alone, not every attn_output. */
static void test_override_match(void) {
    TEST_ASSERT(qmix_pattern_matches("output.weight", "output") &&
                    !qmix_pattern_matches("blk.0.attn_output.weight", "output"),
                "output matches output.weight, not attn_output");
    TEST_ASSERT(qmix_pattern_matches("blk.3.attn_q.weight", "attn_q") &&
                    qmix_pattern_matches("blk.3.attn_q.weight", "blk.3.attn_q") &&
                    !qmix_pattern_matches("blk.3.attn_q_norm.weight", "attn_q"),
                "attn_q matches attn_q.weight, not attn_q_norm");
    TEST_ASSERT(!qmix_pattern_matches("blk.10.ffn_down.weight", "blk.1") &&
                    qmix_pattern_matches("blk.1.ffn_down.weight", "blk.1") &&
                    !qmix_pattern_matches("output.weight", ""),
                "blk.1 is layer 1 only; an empty pattern matches nothing");
    TEST_ASSERT(qmix_pattern_matches("blk.1.attn_q.weight", "blk.1.") &&
                    !qmix_pattern_matches("blk.10.attn_q.weight", "blk.1.") &&
                    qmix_pattern_matches("blk.1.attn_q.weight", ".attn_q") &&
                    !qmix_pattern_matches("blk.1.attn_q_norm.weight", ".attn_q") &&
                    !qmix_pattern_matches("blk.1.attn_q.weight", "."),
                "a pattern's own edge dot is a part boundary: blk.1. is layer 1 only");
    const QmixOverride ov[2] = { { "output", GGUF_TYPE_F16 }, { "attn_output", GGUF_TYPE_Q8_0 } };
    QmixState qs;
    memset(&qs, 0, sizeof(qs));
    qs.ftype = QMIX_FTYPE_TR3;
    qs.ov = ov;
    qs.n_ov = 2;
    const char *names[3] = { "blk.0.attn_output.weight", "output.weight", "token_embd.weight" };
    qmix_prepare(&qs, names, 3);
    TEST_ASSERT(qmix_override_index(&qs, "output.weight") == 0 &&
                    qmix_override_index(&qs, "blk.0.attn_output.weight") == 1 &&
                    qmix_override_index(&qs, "token_embd.weight") < 0,
                "each name takes the first pattern that matches it");
    TEST_ASSERT(qmix_tensor_type(&qs, "output.weight", 2, 576, GGUF_TYPE_F32) == GGUF_TYPE_F16 &&
                    qmix_tensor_type(&qs, "blk.0.attn_output.weight", 2, 576, GGUF_TYPE_F32) ==
                        GGUF_TYPE_Q8_0,
                "output=F16 sets the head; attn_output keeps its own pattern's type");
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
    RUN_TEST(test_groups);
    RUN_TEST(test_gguf_type);
    RUN_TEST(test_ldlq);
    RUN_TEST(test_lamq_artifact);
    RUN_TEST(test_lamq_refused);
    RUN_TEST(test_mix);
    RUN_TEST(test_override_match);
    TEST_SUMMARY();
}
